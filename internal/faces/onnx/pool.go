// @file pool.go
// @description A small free list of float32 buffers by exact length. Run hands intermediate tensors back after their last use, and NewFloat reuses them, so a photo's inference allocates the activation buffers once per shape instead of every time (about 120 MB of garbage per photo for the detector alone).
// Used by: tensor.go (NewFloat), model.go (Run).
//
// The list is bounded (poolLimit bytes) so it cannot grow without limit (Compass keeps its models loaded, so the list is never dropped).
package onnx

import (
	"math/bits"
	"sync"
)

// poolLimit caps the bytes kept in the free list.
const poolLimit = 32 << 20

var pool struct {
	mu    sync.Mutex
	free  map[int][][]float32
	bytes int
}

// class rounds a length up to the next step of an eighth of its power of two, so photos of slightly different sizes
// (and so tensors of slightly different lengths) share buffers.
func class(n int) int {
	if n < 64 {
		return n
	}
	shift := bits.Len(uint(n)) - 4
	return (n + (1 << shift) - 1) >> shift << shift
}

// getBuffer returns a zeroed buffer of n floats.
func getBuffer(n int) []float32 {
	c := class(n)
	pool.mu.Lock()
	if l := pool.free[c]; len(l) > 0 {
		b := l[len(l)-1]
		pool.free[c] = l[:len(l)-1]
		pool.bytes -= 4 * c
		pool.mu.Unlock()
		b = b[:n]
		clear(b)
		return b
	}
	pool.mu.Unlock()
	return make([]float32, n, c)
}

// putBuffer offers a buffer back; it is dropped when the list is full.
func putBuffer(b []float32) {
	n := cap(b)
	if n == 0 || class(n) != n {
		return // not one of ours (a tensor made by FromFloats)
	}
	b = b[:n]
	pool.mu.Lock()
	defer pool.mu.Unlock()
	if pool.bytes+4*n > poolLimit {
		return
	}
	if pool.free == nil {
		pool.free = map[int][][]float32{}
	}
	pool.free[n] = append(pool.free[n], b)
	pool.bytes += 4 * n
}

// PooledBytes is the size of the free list (tests, diagnostics).
func PooledBytes() int {
	pool.mu.Lock()
	defer pool.mu.Unlock()
	return pool.bytes
}
