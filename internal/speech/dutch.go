package speech

import (
	"regexp"
	"strings"
)

// The Dutch model stumbles over digits: it repeats or draws out words until the sentence takes twice its time. So
// numbers, times, dates, amounts and the units and short forms around them are written out before it reads them.

var (
	nlUnits = strings.Fields("nul een twee drie vier vijf zes zeven acht negen tien elf twaalf dertien veertien vijftien zestien zeventien achttien negentien")
	nlTens  = strings.Fields("x x twintig dertig veertig vijftig zestig zeventig tachtig negentig")
	nlMonth = strings.Fields("x januari februari maart april mei juni juli augustus september oktober november december")
)

// nlUnder writes 0 to 9999 as one word, the thousands apart.
func nlUnder(n int) string {
	switch {
	case n < 20:
		return nlUnits[n]
	case n < 100:
		t, u := nlTens[n/10], n%10
		if u == 0 {
			return t
		}
		and := "en"
		if strings.HasSuffix(nlUnits[u], "e") {
			and = "ën"
		}
		return nlUnits[u] + and + t
	case n < 1000:
		return nlHundreds(n/100, n%100, "")
	case n >= 1100 && n/100%10 != 0 && n < 10000:
		return nlHundreds(n/100, n%100, " ")
	}
	return join(nlThousand(n/1000), n%1000)
}

func nlHundreds(h, rest int, sep string) string {
	s := "honderd"
	if h > 1 {
		s = nlUnder(h) + s
	}
	if rest == 0 {
		return s
	}
	return s + sep + nlUnder(rest)
}

func nlThousand(n int) string {
	if n == 1 {
		return "duizend"
	}
	return nlUnder(n) + "duizend"
}

func join(head string, rest int) string {
	if rest == 0 {
		return head
	}
	return head + " " + nlUnder(rest)
}

// nlInt writes a run of digits: as a number, or digit by digit when it is a code (a leading zero, or very long).
func nlInt(d string) string {
	if len(d) > 1 && d[0] == '0' || len(d) > 12 {
		return nlDigits(d)
	}
	n := 0
	for _, c := range d {
		n = n*10 + int(c-'0')
	}
	if n == 1 {
		return "één"
	}
	var parts []string
	for _, big := range []struct {
		size int
		name string
	}{{1_000_000_000, "miljard"}, {1_000_000, "miljoen"}} {
		if n >= big.size {
			parts = append(parts, nlInt(itoa(n/big.size)), big.name)
			n %= big.size
		}
	}
	switch {
	case n == 0 && len(parts) > 0:
	case n >= 10000:
		parts = append(parts, join(nlThousand(n/1000), n%1000))
	default:
		parts = append(parts, nlUnder(n))
	}
	return strings.Join(parts, " ")
}

func nlDigits(d string) string {
	out := make([]string, len(d))
	for i, c := range d {
		out[i] = nlUnits[c-'0']
		if c == '1' {
			out[i] = "één"
		}
	}
	return strings.Join(out, " ")
}

// nlYear writes a bare number, with 1984 read as a year ("negentien vierentachtig").
func nlYear(d string) string {
	if len(d) == 4 && d[0] == '1' && d[1] >= '4' && d[2] != '0' {
		return nlInt(d[:2]) + " " + nlInt(d[2:])
	}
	return nlInt(d)
}

func nlFraction(d string) string {
	if d[0] == '0' || len(d) > 2 {
		return nlDigits(d)
	}
	return nlInt(d)
}

func nlOrdinal(d string) string {
	switch w := nlInt(d); {
	case w == "één":
		return "eerste"
	case w == "drie":
		return "derde"
	case w == "acht":
		return "achtste"
	case strings.HasSuffix(w, "een"), strings.HasSuffix(w, "honderd"), strings.HasSuffix(w, "duizend"), strings.HasSuffix(w, "tig"), strings.HasSuffix(w, "joen"):
		if strings.HasSuffix(w, "honderdeen") || w == "een" {
			return strings.TrimSuffix(w, "een") + "eerste"
		}
		return w + "ste"
	case strings.HasSuffix(w, "drie"):
		return strings.TrimSuffix(w, "drie") + "derde"
	default:
		return w + "de"
	}
}

func digits(s string) string { return strings.ReplaceAll(s, ".", "") }

// nlNumber writes "1.250" and "3,5".
func nlNumber(s string) string {
	whole, frac, ok := strings.Cut(s, ",")
	if !ok {
		return nlInt(digits(whole))
	}
	return nlInt(digits(whole)) + " komma " + nlFraction(frac)
}

type rule struct {
	re *regexp.Regexp
	f  func(m []string) string
}

func apply(text string, rules []rule) string {
	for _, r := range rules {
		text = r.re.ReplaceAllStringFunc(text, func(s string) string { return r.f(r.re.FindStringSubmatch(s)) })
	}
	return text
}

const nlNum = `(\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+(?:,\d+)?)`

var nlUnitNames = map[string]string{
	"%": "procent", "°C": "graden", "°": "graden", "km/u": "kilometer per uur", "km²": "vierkante kilometer", "km2": "vierkante kilometer",
	"m²": "vierkante meter", "m2": "vierkante meter", "m³": "kubieke meter", "m3": "kubieke meter", "km": "kilometer", "cm": "centimeter",
	"mm": "millimeter", "m": "meter", "kg": "kilo", "mg": "milligram", "ml": "milliliter", "kWh": "kilowattuur", "kW": "kilowatt",
	"GB": "gigabyte", "MB": "megabyte", "TB": "terabyte", "mln": "miljoen", "mld": "miljard",
}

var nlShort = map[string]string{
	"bijv.": "bijvoorbeeld", "bv.": "bijvoorbeeld", "d.w.z.": "dat wil zeggen", "o.a.": "onder andere", "m.b.t.": "met betrekking tot",
	"i.v.m.": "in verband met", "t.o.v.": "ten opzichte van", "t/m": "tot en met", "ca.": "circa", "nr.": "nummer", "dr.": "dokter",
	"dhr.": "de heer", "mevr.": "mevrouw", "drs.": "doctorandus", "prof.": "professor", "jl.": "jongstleden", "a.s.": "aanstaande",
	"incl.": "inclusief", "excl.": "exclusief", "enz.": "enzovoort", "etc.": "et cetera", "m.a.w.": "met andere woorden",
	"e.d.": "en dergelijke", "n.a.v.": "naar aanleiding van", "z.s.m.": "zo snel mogelijk",
}

var nlMoney = map[string]string{"€": "euro", "$": "dollar", "£": "pond"}

var nlRules = []rule{
	{regexp.MustCompile(`(?i)\b(?:bijv|bv|d\.w\.z|o\.a|m\.b\.t|i\.v\.m|t\.o\.v|ca|nr|dr|dhr|mevr|drs|prof|jl|a\.s|incl|excl|enz|etc|m\.a\.w|e\.d|n\.a\.v|z\.s\.m)\.|\bt/m\b`),
		func(m []string) string { return nlShort[strings.ToLower(m[0])] }},
	// € 3,5 miljoen; € 2,50; € 1.250,-
	{regexp.MustCompile(`([€$£])\s?` + nlNum + `(?:,[-–])?(\s(?:duizend|miljoen|miljard)\b)?`), func(m []string) string {
		whole, cents, ok := strings.Cut(m[2], ",")
		if m[3] == "" && ok && len(cents) == 2 {
			out := nlInt(digits(whole)) + " " + nlMoney[m[1]]
			if cents != "00" {
				out += " " + nlInt(strings.TrimPrefix(cents, "0"))
			}
			return out
		}
		return nlNumber(m[2]) + m[3] + " " + nlMoney[m[1]]
	}},
	{regexp.MustCompile(`\b(\d{1,2})[-/](\d{1,2})[-/](\d{4})\b`), func(m []string) string {
		month := atoi(m[2])
		if month < 1 || month > 12 {
			return m[0]
		}
		return nlInt(strings.TrimPrefix(m[1], "0")) + " " + nlMonth[month] + " " + nlYear(m[3])
	}},
	// 22.30 uur, 07:25
	{regexp.MustCompile(`\b([01]?\d|2[0-3])(?:\.([0-5]\d)\s?(?:uur|u)\b|:([0-5]\d)(?:\s?(?:uur|u)\b)?)`), func(m []string) string {
		out := nlInt(strings.TrimPrefix(m[1], "0")) + " uur"
		if m[1] == "0" || m[1] == "00" {
			out = "nul uur"
		}
		if min := atoi(m[2] + m[3]); min > 0 {
			out += " " + nlInt(itoa(min))
		}
		return out
	}},
	// 2.6.0: a version, not a number.
	{regexp.MustCompile(`\b\d+(?:\.\d+){2,}\b`), func(m []string) string {
		if thousands.MatchString(m[0]) {
			return nlInt(digits(m[0]))
		}
		return nlDots(m[0])
	}},
	{regexp.MustCompile(`(^|\s)[-−](\d)`), func(m []string) string { return m[1] + "min " + m[2] }},
	{regexp.MustCompile(nlNum + `\s?(%|°C|°|km/u|km²|km2|m²|m2|m³|m3|km|cm|mm|kg|mg|ml|kWh|kW|GB|MB|TB|mln|mld|m)($|[^\p{L}\d])`),
		func(m []string) string { return nlNumber(m[1]) + " " + nlUnitNames[m[2]] + m[3] }},
	{regexp.MustCompile(`\b(\d+)(?:e|ste|de)\b`), func(m []string) string { return nlOrdinal(m[1]) }},
	{regexp.MustCompile(`\b(\d+)-(\p{Ll}{3,})`), func(m []string) string { // 26-jarige
		if m[1] == "1" {
			return "een" + m[2]
		}
		return nlInt(m[1]) + m[2]
	}},
	// 10-12 and 2019–2021 are ranges, 3-1 a score.
	{regexp.MustCompile(`\b(\d+)\s?[-–]\s?(\d+)\b`), func(m []string) string {
		if a, b := atoi(m[1]), atoi(m[2]); a < b && b >= 10 && len(m[1]) <= 4 && len(m[2]) <= 4 {
			return nlYear(m[1]) + " tot " + nlYear(m[2])
		}
		return nlInt(m[1]) + " " + nlInt(m[2])
	}},
	{regexp.MustCompile(`\b\d{1,3}(?:\.\d{3})+(?:,\d+)?\b`), func(m []string) string { return nlNumber(m[0]) }},
	{regexp.MustCompile(`\b\d+,\d+\b`), func(m []string) string { return nlNumber(m[0]) }},
	{regexp.MustCompile(`\b\d+\.\d+\b`), func(m []string) string { return nlDots(m[0]) }},
	// A12, H5N1: letters and digits apart.
	{regexp.MustCompile(`(\p{L})(\d+)`), func(m []string) string { return m[1] + " " + nlInt(m[2]) }},
	{regexp.MustCompile(`(\d+)(\p{L})`), func(m []string) string { return nlInt(m[1]) + " " + m[2] }},
	{regexp.MustCompile(`\d+`), func(m []string) string { return nlYear(m[0]) }},
	{regexp.MustCompile(`\s&\s`), func([]string) string { return " en " }},
}

var thousands = regexp.MustCompile(`^\d{1,3}(?:\.\d{3})+$`)

func nlDots(s string) string {
	parts := strings.Split(s, ".")
	for i, p := range parts {
		parts[i] = nlInt(p)
	}
	return strings.Join(parts, " punt ")
}

func dutch(text string) string { return apply(text, nlRules) }

func atoi(s string) int {
	n := 0
	for _, c := range s {
		n = n*10 + int(c-'0')
	}
	return n
}
