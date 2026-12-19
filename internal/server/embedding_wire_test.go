// @file embedding_wire_test.go
// @description Pins the wire format of a face embedding: 128 unit-length floats as little-endian float32 in base64, byte for byte.
// Drift's TestCompassEmbeddingWire (backend/internal/faces/wire_test.go in the drift repo) decodes the same literal; change both together.
package server

import (
	"math"
	"testing"
)

// wireFixture is v[i] = (i+1)/|(1..128)|, as float32. Same literal as in Drift's test.
const wireFixture = "vNqbOrzaGzsayGk7vNqbO2vRwjsayOk7ZF8IPLzaGzwTVi88a9FCPMJMVjwayGk8cUN9PGRfiDwQHZI8vNqbPGiYpTwTVq88vxO5PGvRwjwXj8w8wkzWPG4K4DwayOk8xoXzPHFD/TyPgAM9ZF8IPTo+DT0QHRI95vsWPbzaGz2SuSA9aJglPT53Kj0TVi896TQ0Pb8TOT2V8j09a9FCPUGwRz0Xj0w97G1RPcJMVj2YK1s9bgpgPUTpZD0ayGk98KZuPcaFcz2bZHg9cUN9PSQRgT2PgIM9+e+FPWRfiD3Pzoo9Oj6NPaWtjz0QHZI9e4yUPeb7lj1Ra5k9vNqbPSdKnj2SuaA9/SijPWiYpT3TB6g9PneqPajmrD0TVq89fsWxPek0tD1UpLY9vxO5PSqDuz2V8r09AGLAPWvRwj3WQMU9QbDHPawfyj0Xj8w9gv7OPext0T1X3dM9wkzWPS282D2YK9s9A5vdPW4K4D3ZeeI9ROnkPa9Y5z0ayOk9hTfsPfCm7j1bFvE9xoXzPTH19T2bZPg9BtT6PXFD/T3csv89JBEBPtlIAj6PgAM+RLgEPvnvBT6vJwc+ZF8IPhqXCT7Pzgo+hQYMPjo+DT7wdQ4+pa0PPlvlED4QHRI+xlQTPnuMFD4xxBU+5vsWPpszGD5Raxk+BqMaPrzaGz4="

func TestEmbeddingWireFormat(t *testing.T) {
	var s float64
	for i := 0; i < 128; i++ {
		s += float64(i+1) * float64(i+1)
	}
	n := math.Sqrt(s)
	v := make([]float32, 128)
	for i := range v {
		v[i] = float32(float64(i+1) / n)
	}
	if got := f32b64(v); got != wireFixture {
		t.Fatalf("f32b64 changed the embedding wire format:\ngot  %s\nwant %s", got, wireFixture)
	}
}
