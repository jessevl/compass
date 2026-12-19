// @file embedding.go
// @description Face embeddings: SFace's 128 numbers normalized to unit length. Compass returns them as little-endian float32 in base64 (docs/api.md); Drift does the cosine matching and stores them as float16.
// Used by: engine.go.
package faces

import "math"

// Dim is the length of an SFace embedding.
const Dim = 128

// Embedding is a unit-length face embedding.
type Embedding [Dim]float32

// normalize scales v to unit length; ok is false for a zero vector.
func normalize(v []float32) (Embedding, bool) {
	var e Embedding
	var s float64
	for _, x := range v {
		s += float64(x) * float64(x)
	}
	if s == 0 || len(v) != Dim {
		return e, false
	}
	inv := float32(1 / math.Sqrt(s))
	for i, x := range v {
		e[i] = x * inv
	}
	return e, true
}
