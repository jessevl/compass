package speech

import (
	"strings"
	"testing"
)

func TestDutch(t *testing.T) {
	for in, want := range map[string]string{
		"Het gebeurde om 07.25 uur.":                   "Het gebeurde om zeven uur vijfentwintig.",
		"Rond 22.30 uur en om 8:05.":                   "Rond tweeëntwintig uur dertig en om acht uur vijf.",
		"Om 19.00 uur begint het, om 00:15 stopt het.": "Om negentien uur begint het, om nul uur vijftien stopt het.",
		"Zo'n 6000 mensen, 1.250 in 2018.":             "Zo'n zesduizend mensen, twaalfhonderd vijftig in tweeduizend achttien.",
		"In 1984 en 1905.":                             "In negentien vierentachtig en negentienhonderd vijf.",
		"Een 26-jarige op de 3e plaats, de 21ste.":     "Een zesentwintigjarige op de derde plaats, de eenentwintigste.",
		"De 1e, 8e, 12e en 100ste.":                    "De eerste, achtste, twaalfde en honderdste.",
		"De rente steeg met 3,5% naar € 1.250.":        "De rente steeg met drie komma vijf procent naar twaalfhonderd vijftig euro.",
		"Het kost €2,50 of € 3,5 miljoen.":             "Het kost twee euro vijftig of drie komma vijf miljoen euro.",
		"Voor $ 10,- op 12-05-2026.":                   "Voor tien dollar op twaalf mei tweeduizend zesentwintig.",
		"Ajax won met 3-1, tussen 10-12 graden.":       "Ajax won met drie één, tussen tien tot twaalf graden.",
		"Van 2019–2021 was het -5 °C.":                 "Van tweeduizend negentien tot tweeduizend eenentwintig was het min vijf graden.",
		"Versie 2.6.0 op de A12, bel 0612345678.":      "Versie twee punt zes punt nul op de A twaalf, bel nul zes één twee drie vier vijf zes zeven acht.",
		"12.345.678 euro, d.w.z. 120 km/u.":            "twaalf miljoen driehonderdvijfenveertigduizend zeshonderdachtenzeventig euro, dat wil zeggen honderdtwintig kilometer per uur.",
		"Het is 33 m² (ca. 4 m hoog).":                 "Het is drieëndertig vierkante meter (circa vier meter hoog).",
		"Geen cijfers, de dr. niet.":                   "Geen cijfers, de dokter niet.",
		"1 op 1 miljoen":                               "één op één miljoen",
	} {
		if got := dutch(in); got != want {
			t.Errorf("%q\n got %q\nwant %q", in, got, want)
		}
	}
}

// Nothing with a digit in it reaches the model.
func TestDutchLeavesNoDigits(t *testing.T) {
	for _, s := range []string{"99.99.999-1a2b3c", "€ 1,234 $5 £6,7", "1/2 3x4 5.6,7 8:99 12-13-14", "00 007 1.2.3.4", "99999999999999999999", "31-13-2026"} {
		if got := dutch(s); strings.ContainsAny(got, "0123456789") {
			t.Errorf("%q: %q", s, got)
		}
	}
}
