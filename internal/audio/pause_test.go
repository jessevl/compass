package audio

import (
	"encoding/binary"
	"testing"
)

// pcm makes ms of audio at 24 kHz, loud or silent.
func pcm(ms int, loud bool) []byte {
	b := make([]byte, ms*48)
	for i := 0; loud && i < len(b); i += 2 {
		binary.LittleEndian.PutUint16(b[i:], uint16(3000))
	}
	return b
}

func TestPause(t *testing.T) {
	join := func(parts ...[]byte) (all []byte) {
		for _, p := range parts {
			all = append(all, p...)
		}
		return all
	}
	for _, c := range []struct {
		name string
		in   []byte
		ms   int
	}{
		{"long silence is cut", join(pcm(400, false), pcm(1000, true), pcm(900, false)), 100 + 1000 + 300},
		{"short silence stays", join(pcm(50, false), pcm(1000, true), pcm(120, false)), 1170},
		{"a pause inside stays", join(pcm(500, true), pcm(700, false), pcm(500, true)), 1700},
		{"only silence", pcm(2000, false), 300},
	} {
		for _, chunk := range []int{len(c.in), 3840, 70} {
			p, n := NewPause(24000, 100, 300), 0
			for in := c.in; len(in) > 0; {
				k := min(chunk, len(in))
				n += len(p.Next(in[:k]))
				in = in[k:]
			}
			if n += len(p.End()); n != c.ms*48 {
				t.Errorf("%s, in pieces of %d: %d ms, want %d", c.name, chunk, n/48, c.ms)
			}
		}
	}
}
