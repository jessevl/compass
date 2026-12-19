package tasks

import (
	"regexp"
	"strings"
)

// The day, date, time and amount check for texts the model writes on behalf of the reader (quick replies): every
// such mention must already be in the mail. A small model answering "when suits you?" happily picks "Sunday"; the
// reader would send a commitment they never made.

// whenStems are the day and time words of the suite's two main languages, compounds included ("vrijdagavond",
// "zaterdagochtend"). Their stems are what a mention must share with the mail.
var whenStems = []string{
	"maandag", "dinsdag", "woensdag", "donderdag", "vrijdag", "zaterdag", "zondag",
	"monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
	"januari", "februari", "maart", "april", "mei", "juni", "juli", "augustus", "september", "oktober", "november", "december",
	"january", "february", "june", "july", "august", "october",
	"vandaag", "morgen", "overmorgen", "gisteren", "vanavond", "vanmiddag", "vanochtend", "vanmorgen", "vannacht",
	"today", "tomorrow", "tonight", "yesterday", "weekend", "ochtend", "middag", "avond", "morning", "afternoon",
	"evening", "noon", "midnight", "middernacht", "lunchtijd", "lunchtime",
	"volgende week", "komende week", "deze week", "next week", "this week", "next month", "volgende maand",
	"week", "weken", "maand", "month",
	"euro", "dollar", "pond", "pound",
}

var (
	whenRe = func() *regexp.Regexp {
		alts := make([]string, len(whenStems))
		for i, s := range whenStems {
			alts[i] = regexp.QuoteMeta(s)
		}
		// A stem starts a word ("vrijdagavond", "weekends"); "goedemorgen" and "maybe" do not count.
		return regexp.MustCompile(`(?i)\b(` + strings.Join(alts, "|") + `)\w*`)
	}()
	// Numbers: amounts, dates and clock times ("15:30", "7,50", "3pm"), and the currency signs.
	numRe      = regexp.MustCompile(`\d+`)
	currencyRe = regexp.MustCompile(`[€$£]`)
	// Spelled-out clock times: "half drie", "kwart over vier", "at five", "five o'clock".
	clockRe = regexp.MustCompile(`(?i)\b(half|kwart (over|voor)|om|at|around|rond|tegen)\s+(twee|drie|vier|vijf|zes|zeven|acht|negen|tien|elf|twaalf|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\b|\bo'clock\b`)
)

// newWhen lists the days, dates, times and amounts in text that the source does not give: a day word whose stem is
// not in the source, a number the source does not hold (a clock hour also matches its 12-hour twin), a currency
// sign or a spelled-out clock time the source lacks.
func newWhen(text, source string) []string {
	src := strings.ToLower(source)
	var out []string
	add := func(s string) {
		for _, o := range out {
			if o == s {
				return
			}
		}
		out = append(out, s)
	}
	for _, m := range whenRe.FindAllStringSubmatch(text, -1) {
		if !strings.Contains(src, strings.ToLower(m[1])) {
			add(m[0])
		}
	}
	nums := map[string]bool{}
	for _, n := range numRe.FindAllString(source, -1) {
		nums[strings.TrimLeft(n, "0")] = true
	}
	for _, n := range numRe.FindAllString(text, -1) {
		k := strings.TrimLeft(n, "0")
		if k == "" || nums[k] || nums[twin(k)] {
			continue
		}
		add(n)
	}
	if currencyRe.MatchString(text) && !currencyRe.MatchString(source) && !strings.Contains(src, "euro") {
		add(currencyRe.FindString(text))
	}
	for _, m := range clockRe.FindAllString(text, -1) {
		if !strings.Contains(src, strings.ToLower(m)) {
			add(m)
		}
	}
	return out
}

// twin is a clock hour's other half of the day ("15" ↔ "3"); other numbers have none.
func twin(n string) string {
	h := 0
	for _, r := range n {
		h = h*10 + int(r-'0')
		if h > 24 {
			return ""
		}
	}
	switch {
	case h >= 13 && h <= 23:
		return itoa(h - 12)
	case h >= 1 && h <= 11:
		return itoa(h + 12)
	}
	return ""
}

func itoa(n int) string {
	if n < 10 {
		return string(rune('0' + n))
	}
	return string(rune('0'+n/10)) + string(rune('0'+n%10))
}

// mailWhen lists the source's own day, date, time and amount mentions, for the prompt (at most 12, in order).
func mailWhen(source string) []string {
	var out []string
	seen := map[string]bool{}
	for _, re := range []*regexp.Regexp{whenRe, clockRe} {
		for _, m := range re.FindAllString(source, -1) {
			k := strings.ToLower(m)
			if !seen[k] && len(out) < 12 {
				seen[k] = true
				out = append(out, m)
			}
		}
	}
	return out
}
