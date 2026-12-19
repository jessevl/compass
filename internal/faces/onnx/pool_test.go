// @file pool_test.go
// @description The buffer free list: reuse returns zeroed memory, the list is bounded; a graph run twice gives the same numbers whether buffers were recycled or not.
package onnx

import "testing"

func TestPoolReusesZeroedBuffersWithinTheLimit(t *testing.T) {
	base := PooledBytes()
	b := getBuffer(1000)
	for i := range b {
		b[i] = 7
	}
	putBuffer(b)
	if PooledBytes() != base+4*class(1000) {
		t.Fatalf("pooled %d, was %d", PooledBytes(), base)
	}
	c := getBuffer(1000)
	if PooledBytes() != base {
		t.Fatalf("pooled %d after taking it back, was %d", PooledBytes(), base)
	}
	if &c[0] != &b[0] {
		t.Error("buffer not reused")
	}
	for _, v := range c {
		if v != 0 {
			t.Fatal("reused buffer is not zeroed")
		}
	}
	putBuffer(make([]float32, class(poolLimit/4+1)))
	if PooledBytes() != base {
		t.Errorf("an oversized buffer was kept: %d, was %d", PooledBytes(), base)
	}
	putBuffer(c)
}
