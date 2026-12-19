// @file tensor.go
// @description The tensor of the inference engine: a shape with either float32 data (activations, weights) or int64 data (shapes, indices, axes).
// Used by: the ops, the graph runner, internal/faces (inputs and outputs).
package onnx

import "fmt"

// Tensor is a dense row-major tensor. Int tensors keep their values in I, all others in F.
type Tensor struct {
	Shape []int
	F     []float32
	I     []int64
	Int   bool
}

// NewFloat makes a zeroed float tensor of the shape (its buffer may come from the free list, see pool.go).
func NewFloat(shape ...int) *Tensor {
	return &Tensor{Shape: append([]int(nil), shape...), F: getBuffer(sizeOf(shape))}
}

// FromFloats wraps data (not copied) with a shape; it panics when the sizes differ, which is a programming error.
func FromFloats(data []float32, shape ...int) *Tensor {
	if sizeOf(shape) != len(data) {
		panic(fmt.Sprintf("onnx: %d values for shape %v", len(data), shape))
	}
	return &Tensor{Shape: append([]int(nil), shape...), F: data}
}

// FromInts makes an int tensor.
func FromInts(data []int64, shape ...int) *Tensor {
	if sizeOf(shape) != len(data) {
		panic(fmt.Sprintf("onnx: %d values for shape %v", len(data), shape))
	}
	return &Tensor{Shape: append([]int(nil), shape...), I: data, Int: true}
}

// Len is the number of elements.
func (t *Tensor) Len() int { return sizeOf(t.Shape) }

func sizeOf(shape []int) int {
	n := 1
	for _, d := range shape {
		n *= d
	}
	return n
}

// ints returns the tensor's values as int64 (float tensors are truncated), for shape and axis inputs.
func (t *Tensor) ints() []int64 {
	if t.Int {
		return t.I
	}
	out := make([]int64, len(t.F))
	for i, v := range t.F {
		out[i] = int64(v)
	}
	return out
}

// strides are the row-major element strides of a shape.
func strides(shape []int) []int {
	s := make([]int, len(shape))
	acc := 1
	for i := len(shape) - 1; i >= 0; i-- {
		s[i] = acc
		acc *= shape[i]
	}
	return s
}

func sameShape(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}
