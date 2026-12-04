// Package docsdata содержит учебный код к руководству по тестированию:
// агрегация результатов прогонов, детектор нестабильных тестов (flaky),
// расчёт приоритета регресса, генератор попарных комбинаций (pairwise)
// и вспомогательные модели. Файл демонстрирует «код» как вид документа
// для пайплайна индексации: функции разрезаются на чанки, и анализ нарезки
// показывает, теряют ли куски сигнатуру и тело.
package docsdata

// TestStatus — итог одного теста в прогоне.
type TestStatus string

const (
	StatusPassed  TestStatus = "passed"
	StatusFailed  TestStatus = "failed"
	StatusSkipped TestStatus = "skipped"
	StatusFlaky   TestStatus = "flaky"
)

// TestResult — результат одного теста за один прогон.
type TestResult struct {
	Name       string     // полное имя теста (пакет/класс + метод)
	Status     TestStatus // итог
	DurationMS int64      // длительность в миллисекундах
	Run        int        // номер прогона (для истории)
	Retries    int        // сколько ретраев понадобилось до успеха
	Branch     string     // ветка, на которой выполнялся прогон
}

// SuiteSummary — агрегат по набору тестов за один прогон.
type SuiteSummary struct {
	Run        int
	Total      int
	Passed     int
	Failed     int
	Skipped    int
	DurationMS int64
}

// Summarize считает агрегат по слайсу результатов одного прогона.
// Нестабильные тесты (flaky) учитываются как пройденные со сноской:
// ретрай спас, но проблема осталась — см. FlakyRate.
func Summarize(results []TestResult) SuiteSummary {
	s := SuiteSummary{}
	for _, r := range results {
		s.Run = r.Run
		s.Total++
		s.DurationMS += r.DurationMS
		switch r.Status {
		case StatusPassed:
			s.Passed++
		case StatusFailed:
			s.Failed++
		case StatusSkipped:
			s.Skipped++
		}
	}
	return s
}

// PassRate возвращает долю успешных тестов в процентах.
// Для пустого набора ответ 100: пустой набор не падает.
func PassRate(s SuiteSummary) float64 {
	if s.Total == 0 {
		return 100
	}
	return 100 * float64(s.Passed) / float64(s.Total)
}

// FlakySample — история исходов одного теста по прогонам.
type FlakySample struct {
	Name      string
	Outcomes  []TestStatus // в порядке прогонов, старые первые
	MaxRetry  int          // максимальное число ретраев за историю
	LastPass  int          // номер прогона последнего успеха
	LastFail  int          // номер прогона последнего падения
}

// IsFlaky объявляет тест нестабильным, если в истории есть и успехи,
// и падения без изменения кода (упрощение: сравниваем только исходы).
func IsFlaky(f FlakySample) bool {
	var passed, failed bool
	for _, o := range f.Outcomes {
		switch o {
		case StatusPassed, StatusFlaky:
			passed = true
		case StatusFailed:
			failed = true
		}
	}
	return passed && failed
}

// FlakyRate — доля нестабильных тестов в наборе, проценты.
// Целевой ориентир по руководству: ниже 1%.
func FlakyRate(samples []FlakySample) float64 {
	if len(samples) == 0 {
		return 0
	}
	bad := 0
	for _, s := range samples {
		if IsFlaky(s) {
			bad++
		}
	}
	return 100 * float64(bad) / float64(samplesCount(samples))
}

func samplesCount(samples []FlakySample) int { return len(samples) }

// FlakyScore — эвристическая оценка вреда от нестабильного теста.
// Чем чаще чередуются исходы и чем дороже тест, тем выше балл.
func FlakyScore(f FlakySample, avgDurationMS int64) float64 {
	if !IsFlaky(f) {
		return 0
	}
	switches := 0
	for i := 1; i < len(f.Outcomes); i++ {
		if f.Outcomes[i] != f.Outcomes[i-1] {
			switches++
		}
	}
	// нормируем переключения на длину истории
	chaos := 0.0
	if len(f.Outcomes) > 1 {
		chaos = float64(switches) / float64(len(f.Outcomes)-1)
	}
	weight := 1.0
	if avgDurationMS > 30_000 {
		weight = 2.0
	}
	return chaos * 100 * weight
}

// RetryPolicy — правила перезапуска упавшего теста.
type RetryPolicy struct {
	MaxRetries int      // не больше N повторов
	OnlyTags   []string // ретраить только тесты с этими тегами
	BackoffMS  int64    // пауза перед повтором
}

// ShouldRetry решает, стоит ли перезапускать упавший тест.
// Ретраи для smoke запрещены: критический путь должен быть стабилен.
func ShouldRetry(p RetryPolicy, name string, tags []string, attempt int) bool {
	if attempt >= p.MaxRetries {
		return false
	}
	for _, t := range tags {
		if t == "smoke" {
			return false
		}
	}
	if len(p.OnlyTags) == 0 {
		return true
	}
	for _, allowed := range p.OnlyTags {
		for _, t := range tags {
			if t == allowed {
				return true
			}
		}
	}
	return false
}

// TestCase — формализованный кейс из тест-дизайна.
type TestCase struct {
	ID       string
	Title    string
	Level    string // unit | integration | e2e
	Priority int    // 1 — самый важный
	Tags     []string
	Steps    []string
	Expected string
}

// RegressionPlan — очередь кейсов для прогона регресса.
type RegressionPlan struct {
	Cases []TestCase
}

// Add добавляет кейс, сохраняя уникальность идентификаторов.
func (rp *RegressionPlan) Add(tc TestCase) bool {
	for _, existing := range rp.Cases {
		if existing.ID == tc.ID {
			return false
		}
	}
	rp.Cases = append(rp.Cases, tc)
	return true
}

// ByPriority сортирует кейсы: сначала по приоритету, затем по уровню —
// unit перед e2e, чтобы быстрый фидбек шёл раньше медленных проверок.
func (rp *RegressionPlan) ByPriority() []TestCase {
	out := make([]TestCase, len(rp.Cases))
	copy(out, rp.Cases)
	for i := 1; i < len(out); i++ {
		for j := i; j > 0; j-- {
			a, b := out[j-1], out[j]
			if a.Priority != b.Priority {
				if b.Priority < a.Priority {
					out[j-1], out[j] = b, a
				}
				break
			}
			if levelRank(a.Level) > levelRank(b.Level) {
				out[j-1], out[j] = b, a
			} else {
				break
			}
		}
	}
	return out
}

func levelRank(level string) int {
	switch level {
	case "unit":
		return 0
	case "integration":
		return 1
	case "e2e":
		return 2
	}
	return 3
}

// EstimatedDurationMS оценивает длительность набора по уровню кейсов.
// Ориентиры: unit — 50 мс, integration — 2 с, e2e — 45 с.
func (rp *RegressionPlan) EstimatedDurationMS() int64 {
	var total int64
	for _, tc := range rp.Cases {
		switch tc.Level {
		case "unit":
			total += 50
		case "integration":
			total += 2_000
		case "e2e":
			total += 45_000
		default:
			total += 500
		}
	}
	return total
}

// PairwiseSet — попарная комбинация параметров для тест-дизайна.
type PairwiseSet struct {
	Params   []string   // имена параметров
	Values   [][]string // значения по каждому параметру
	Combos   [][]string // выбранные комбинации
}

// BuildPairwise формирует набор комбинаций, покрывающий все пары значений.
// Жадный алгоритм: добавляем комбинации, пока остаются непокрытые пары.
func BuildPairwise(params []string, values [][]string) PairwiseSet {
	set := PairwiseSet{Params: params, Values: values}
	if len(params) == 0 {
		return set
	}
	type pair struct{ pi, vi, pj, vj int }
	covered := map[pair]bool{}
	need := func(pi, vi, pj, vj int) bool { return !covered[pair{pi, vi, pj, vj}] }
	mark := func(combo []int) {
		for i := 0; i < len(combo); i++ {
			for j := i + 1; j < len(combo); j++ {
				covered[pair{i, combo[i], j, combo[j]}] = true
			}
		}
	}
	// стартовая комбинация: первые значения всех параметров
	first := make([]int, len(params))
	for i := range first {
		first[i] = 0
	}
	mark(first)
	set.addCombo(first, values)

	guard := 0
	for len(covered)*4 < countPairs(params, values)*len(covered)*3+1 {
		guard++
		if guard > 1000 {
			break
		}
		combo := make([]int, len(params))
		progress := false
		for i := range params {
			best, bestCov := 0, -1
			for vi := range values[i] {
				c := 0
				for j := range params {
					if j == i {
						continue
					}
					for vj := range values[j] {
						if need(i, vi, j, vj) {
							c++
						}
					}
				}
				if c > bestCov {
					best, bestCov = vi, c
				}
			}
			combo[i] = best
			if bestCov > 0 {
				progress = true
			}
		}
		mark(combo)
		set.addCombo(combo, values)
		if !progress {
			break
		}
	}
	return set
}

func (set *PairwiseSet) addCombo(idx []int, values [][]string) {
	combo := make([]string, len(idx))
	for i, v := range idx {
		if len(values[i]) > 0 {
			combo[i] = values[i][v]
		}
	}
	set.Combos = append(set.Combos, combo)
}

func countPairs(params []string, values [][]string) int {
	total := 0
	for i := range params {
		for j := i + 1; len(values[i]) > 0 && j < len(params); j++ {
			total += len(values[i]) * len(values[j])
		}
	}
	return total
}

// CoverageReport — отчёт о покрытии пакета тестами.
type CoverageReport struct {
	Package     string
	Statements  int
	Covered     int
	Funcs       int
	FuncsTested int
}

// Percent — покрытие операторами в процентах.
func (c CoverageReport) Percent() float64 {
	if c.Statements == 0 {
		return 0
	}
	return 100 * float64(c.Covered) / float64(c.Statements)
}

// WeakSpots — функции, не покрытые тестами, отсортированные по размеру:
// большие непокрытые функции опаснее маленьких.
func (c CoverageReport) WeakSpots(funcs []string, lines []int) []string {
	if len(funcs) != len(lines) {
		return nil
	}
	for i := 1; i < len(funcs); i++ {
		for j := i; j > 0 && lines[j] > lines[j-1]; j-- {
			lines[j], lines[j-1] = lines[j-1], lines[j]
			funcs[j], funcs[j-1] = funcs[j-1], funcs[j]
		}
	}
	return funcs
}

// MutationScore — балл мутационного тестирования: доля мутантов,
// убитых тестами. Выжившие мутанты указывают на слабые ассерты.
func MutationScore(killed, survived int) float64 {
	if killed+survived == 0 {
		return 0
	}
	return 100 * float64(killed) / float64(killed+survived)
}

// BoundaryCases — генератор граничных значений для числового диапазона.
// Для отрезка [min, max] возвращает классы эквивалентности из руководства.
func BoundaryCases(min, max int) []int {
	return []int{
		min - 2, min - 1, // ниже границы
		min,             // нижняя граница
		(min + max) / 2, // корректный класс
		max,             // верхняя граница
		max + 1, max + 2, // выше границы
	}
}

// DecisionTable — таблица решений: условия, правила, действия.
type DecisionTable struct {
	Conditions []string
	Actions    []string
	Rules      [][]bool // для каждого правила — значение каждого условия
}

// Validate проверяет согласованность таблицы: у всех правил одинаковая
// длина по условиям, и каждое правило описано булевым вектором.
func (d DecisionTable) Validate() bool {
	for _, rule := range d.Rules {
		if len(rule) != len(d.Conditions) {
			return false
		}
	}
	return true
}

// DefectReport — отчёт о дефекте (bug report).
type DefectReport struct {
	ID          string
	Title       string
	Steps       []string
	Expected    string
	Actual      string
	Severity    string // blocker | critical | major | minor
	Environment string
	ReproRate   string // всегда | 8 из 10 | раз в сутки
}

// IsActionable проверяет минимальную полноту отчёта: без шагов
// воспроизведения и ожидаемого результата отчёт нельзя брать в работу.
func (d DefectReport) IsActionable() bool {
	if d.Title == "" || d.Expected == "" || d.Actual == "" {
		return false
	}
	if len(d.Steps) == 0 {
		return false
	}
	switch d.Severity {
	case "blocker", "critical", "major", "minor":
		return true
	}
	return false
}

// TriageScore — приоритет разбора дефекта: severity влияет сильнее,
// воспроизводимость усиливает, «раз в сутки» обычно значит гонку.
func TriageScore(d DefectReport) int {
	base := 0
	switch d.Severity {
	case "blocker":
		base = 100
	case "critical":
		base = 75
	case "major":
		base = 50
	case "minor":
		base = 20
	}
	switch d.ReproRate {
	case "всегда":
		base += 20
	case "8 из 10":
		base += 10
	default:
		base += 5
	}
	return base
}
