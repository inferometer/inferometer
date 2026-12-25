package tasks

import (
	"fmt"
	"time"
)

type calendarFamily struct{}

func init() { Register(calendarFamily{}) }

func (calendarFamily) Name() string                   { return "calendar" }
func (calendarFamily) Grade(it Item, out string) bool { return gradeFinal(it, out) }

func isoDate(t time.Time) string { return t.Format("2006-01-02") }

func (calendarFamily) Generate(seed uint64, difficulty int) Item {
	return genCalendar(seed, difficulty, 1)
}

// GenerateV2 replaces the plain weekday lookup at difficulty 3 and 4 (it was as easy as difficulty 1) with
// weekday arithmetic, and gives the reply room for its working.
func (calendarFamily) GenerateV2(seed uint64, difficulty int) Item {
	it := genCalendar(seed, difficulty, 2)
	it.MaxTokens = 1024
	return it
}

func genCalendar(seed uint64, difficulty, major int) Item {
	d := clampDiff(difficulty)
	r := NewRNG(seed)
	base := time.Date(1990+r.Intn(51), time.Month(1+r.Intn(12)), 1+r.Intn(28), 0, 0, 0, 0, time.UTC)
	spans := []int{30, 120, 400, 2000}
	n := r.Range(2, spans[d-1])
	var prompt, ans string
	kind := r.Intn(5)
	if major >= 2 && d >= 3 && kind == 2 {
		kind = 4
	}
	switch kind {
	case 0:
		prompt = fmt.Sprintf("What date is %d days after %s? Use the proleptic Gregorian calendar and give it as YYYY-MM-DD.", n, isoDate(base))
		ans = isoDate(base.AddDate(0, 0, n))
	case 1:
		prompt = fmt.Sprintf("What date is %d days before %s? Use the proleptic Gregorian calendar and give it as YYYY-MM-DD.", n, isoDate(base))
		ans = isoDate(base.AddDate(0, 0, -n))
	case 2:
		prompt = fmt.Sprintf("Which day of the week was %s? Give the full English weekday name.", isoDate(base))
		ans = base.Weekday().String()
	case 3:
		other := base.AddDate(0, 0, n)
		prompt = fmt.Sprintf("How many days are there from %s to %s (the later date minus the earlier date)?", isoDate(base), isoDate(other))
		ans = fmt.Sprint(n)
	default:
		prompt = fmt.Sprintf("Today is %s. Which day of the week will it be in %d days? Give the full English weekday name.", isoDate(base), n)
		ans = base.AddDate(0, 0, n).Weekday().String()
	}
	prompt += "\n\nFinish with `Final answer: <answer>`."
	return Item{Family: "calendar", Difficulty: d, Prompt: prompt, Answer: ans, MaxTokens: 192}
}
