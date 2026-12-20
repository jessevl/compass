package audio

import "encoding/binary"

// Pause shortens the silence a voice leaves around a sentence, so that sentences follow each other at an even pace.
// It takes 16-bit mono PCM as it arrives: silence is held back until sound follows it.
type Pause struct {
	lead, tail int // bytes of silence kept before and after the sound
	window     int // bytes judged at a time
	started    bool
	rest       []byte // less than a window
	quiet      []byte // silence not handed on yet
}

// quietPeak is the loudest sample that still counts as silence. Soft consonants can be below it, which is why some of
// the silence is always kept.
const quietPeak = 400

// NewPause keeps at most leadMs of silence before the sound and tailMs after it.
func NewPause(rate, leadMs, tailMs int) *Pause {
	ms := rate * 2 / 1000
	return &Pause{lead: leadMs * ms, tail: tailMs * ms, window: 10 * ms}
}

// Next takes the next samples and returns what can be played.
func (p *Pause) Next(pcm []byte) []byte {
	var out []byte
	p.rest = append(p.rest, pcm...)
	for len(p.rest) >= p.window {
		w := p.rest[:p.window]
		p.rest = p.rest[p.window:]
		p.quiet = append(p.quiet, w...)
		if silent(w) {
			continue
		}
		if !p.started {
			p.started = true
			p.quiet = p.quiet[max(0, len(p.quiet)-p.window-p.lead):]
		}
		out = append(out, p.quiet...)
		p.quiet = p.quiet[:0]
	}
	return out
}

// End returns what is left to play after the last samples.
func (p *Pause) End() []byte {
	left := append(p.quiet, p.rest...)
	return left[:min(len(left), p.tail)]
}

func silent(pcm []byte) bool {
	for i := 0; i+1 < len(pcm); i += 2 {
		if v := int16(binary.LittleEndian.Uint16(pcm[i:])); v > quietPeak || v < -quietPeak {
			return false
		}
	}
	return true
}
