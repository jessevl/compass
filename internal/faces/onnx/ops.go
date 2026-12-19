// @file ops.go
// @description The operators of the inference engine, exactly the set YuNet and SFace use: Conv, Gemm, BatchNormalization, Relu, PRelu, Sigmoid, Add, Sub, Mul, MaxPool, Resize (nearest), Transpose, Reshape, Flatten and Dropout (inference: identity).
// Used by: model.go (Run).
//
// An op never changes its inputs: weights are shared by concurrent runs.
package onnx

import (
	"fmt"
	"math"
)

type opFunc func(n Node, in []*Tensor) (*Tensor, error)

var ops = map[string]opFunc{
	"Conv":               opConv,
	"Gemm":               opGemm,
	"BatchNormalization": opBatchNorm,
	"Relu":               unary(func(v float32) float32 { return max(v, 0) }),
	"Sigmoid":            unary(func(v float32) float32 { return float32(1 / (1 + math.Exp(-float64(v)))) }),
	"PRelu":              elementwise(func(x, s float32) float32 { return prelu(x, s) }),
	"Add":                elementwise(func(a, b float32) float32 { return a + b }),
	"Sub":                elementwise(func(a, b float32) float32 { return a - b }),
	"Mul":                elementwise(func(a, b float32) float32 { return a * b }),
	"MaxPool":            opMaxPool,
	"Resize":             opResize,
	"Transpose":          opTranspose,
	"Reshape":            opReshape,
	"Flatten":            opFlatten,
	"Dropout":            func(_ Node, in []*Tensor) (*Tensor, error) { return in[0], nil },
}

func prelu(x, s float32) float32 {
	if x < 0 {
		return x * s
	}
	return x
}

func input(in []*Tensor, i int) *Tensor {
	if i < len(in) {
		return in[i]
	}
	return nil
}

func opConv(n Node, in []*Tensor) (*Tensor, error) {
	if len(in) < 2 || in[0] == nil || in[1] == nil {
		return nil, fmt.Errorf("conv %s: needs input and weights", n.Name)
	}
	p, err := convAttrs(n, in[1])
	if err != nil {
		return nil, err
	}
	return conv2d(in[0], in[1], input(in, 2), p)
}

func opGemm(n Node, in []*Tensor) (*Tensor, error) {
	if len(in) < 2 {
		return nil, fmt.Errorf("gemm %s: needs two inputs", n.Name)
	}
	alpha, beta := float32(1), float32(1)
	if a, ok := n.Attrs["alpha"]; ok {
		alpha = a.F
	}
	if a, ok := n.Attrs["beta"]; ok {
		beta = a.F
	}
	return gemm(in[0], in[1], input(in, 2), alpha, beta, n.Attrs["transA"].I != 0, n.Attrs["transB"].I != 0)
}

// opBatchNorm is inference-mode batch normalization over axis 1: (x-mean)/sqrt(var+eps)*scale+bias.
func opBatchNorm(n Node, in []*Tensor) (*Tensor, error) {
	if len(in) < 5 {
		return nil, fmt.Errorf("batchnorm %s: needs five inputs", n.Name)
	}
	x := in[0]
	eps := float32(1e-5)
	if a, ok := n.Attrs["epsilon"]; ok {
		eps = a.F
	}
	scale, shift, err := bnCoefficients(in[1], in[2], in[3], in[4], eps)
	if err != nil {
		return nil, fmt.Errorf("batchnorm %s: %w", n.Name, err)
	}
	if len(x.Shape) < 2 || x.Shape[1] != len(scale) {
		return nil, fmt.Errorf("batchnorm %s: input %v has not %d channels", n.Name, x.Shape, len(scale))
	}
	out := NewFloat(x.Shape...)
	c := x.Shape[1]
	inner := sizeOf(x.Shape[2:])
	for i := range out.F {
		ch := (i / inner) % c
		out.F[i] = x.F[i]*scale[ch] + shift[ch]
	}
	return out, nil
}

// bnCoefficients turns batch-norm parameters into a per-channel multiply and add (also used to fold it into a Conv).
func bnCoefficients(gamma, beta, mean, variance *Tensor, eps float32) (scale, shift []float32, err error) {
	c := gamma.Len()
	if beta.Len() != c || mean.Len() != c || variance.Len() != c {
		return nil, nil, fmt.Errorf("parameters have different lengths")
	}
	scale, shift = make([]float32, c), make([]float32, c)
	for i := 0; i < c; i++ {
		s := gamma.F[i] / float32(math.Sqrt(float64(variance.F[i]+eps)))
		scale[i] = s
		shift[i] = beta.F[i] - mean.F[i]*s
	}
	return scale, shift, nil
}

func unary(f func(float32) float32) opFunc {
	return func(n Node, in []*Tensor) (*Tensor, error) {
		if len(in) < 1 || in[0] == nil {
			return nil, fmt.Errorf("%s %s: no input", n.OpType, n.Name)
		}
		out := NewFloat(in[0].Shape...)
		for i, v := range in[0].F {
			out.F[i] = f(v)
		}
		return out, nil
	}
}

func elementwise(f func(a, b float32) float32) opFunc {
	return func(n Node, in []*Tensor) (*Tensor, error) {
		if len(in) < 2 || in[0] == nil || in[1] == nil {
			return nil, fmt.Errorf("%s %s: needs two inputs", n.OpType, n.Name)
		}
		out, err := broadcast(in[0], in[1], f)
		if err != nil {
			return nil, fmt.Errorf("%s %s: %w", n.OpType, n.Name, err)
		}
		return out, nil
	}
}

// broadcast applies f elementwise with numpy broadcasting.
func broadcast(a, b *Tensor, f func(a, b float32) float32) (*Tensor, error) {
	if sameShape(a.Shape, b.Shape) {
		out := NewFloat(a.Shape...)
		bf := b.F[:len(a.F)]
		for i, v := range a.F {
			out.F[i] = f(v, bf[i])
		}
		return out, nil
	}
	if b.Len() == 1 && len(b.Shape) <= len(a.Shape) {
		out := NewFloat(a.Shape...)
		s := b.F[0]
		for i, v := range a.F {
			out.F[i] = f(v, s)
		}
		return out, nil
	}
	rank := max(len(a.Shape), len(b.Shape))
	pad := func(s []int) []int {
		p := make([]int, rank)
		for i := range p {
			p[i] = 1
		}
		copy(p[rank-len(s):], s)
		return p
	}
	as, bs := pad(a.Shape), pad(b.Shape)
	shape := make([]int, rank)
	for i := range shape {
		switch {
		case as[i] == bs[i]:
			shape[i] = as[i]
		case as[i] == 1:
			shape[i] = bs[i]
		case bs[i] == 1:
			shape[i] = as[i]
		default:
			return nil, fmt.Errorf("shapes %v and %v do not broadcast", a.Shape, b.Shape)
		}
	}
	ast, bst := strides(as), strides(bs)
	for i := range shape { // a broadcast dimension does not advance
		if as[i] == 1 {
			ast[i] = 0
		}
		if bs[i] == 1 {
			bst[i] = 0
		}
	}
	out := NewFloat(shape...)
	idx := make([]int, rank)
	for i := range out.F {
		ai, bi := 0, 0
		for d := 0; d < rank; d++ {
			ai += idx[d] * ast[d]
			bi += idx[d] * bst[d]
		}
		out.F[i] = f(a.F[ai], b.F[bi])
		for d := rank - 1; d >= 0; d-- {
			idx[d]++
			if idx[d] < shape[d] {
				break
			}
			idx[d] = 0
		}
	}
	return out, nil
}

// opMaxPool is 2-D max pooling without dilation; padding cells never win.
func opMaxPool(n Node, in []*Tensor) (*Tensor, error) {
	x := in[0]
	if len(x.Shape) != 4 {
		return nil, fmt.Errorf("maxpool %s: input must be 4-D", n.Name)
	}
	k := n.Attrs["kernel_shape"].Ints
	if len(k) != 2 {
		return nil, fmt.Errorf("maxpool %s: needs a 2-D kernel_shape", n.Name)
	}
	kh, kw := int(k[0]), int(k[1])
	sh, sw := 1, 1
	if s := n.Attrs["strides"].Ints; len(s) == 2 {
		sh, sw = int(s[0]), int(s[1])
	}
	var pt, pl, pb, pr int
	if p := n.Attrs["pads"].Ints; len(p) == 4 {
		pt, pl, pb, pr = int(p[0]), int(p[1]), int(p[2]), int(p[3])
	}
	ceil := n.Attrs["ceil_mode"].I != 0
	b, c, h, w := x.Shape[0], x.Shape[1], x.Shape[2], x.Shape[3]
	outDim := func(size, pad, kern, stride int) int {
		span := size + pad - kern
		if ceil {
			return (span+stride-1)/stride + 1
		}
		return span/stride + 1
	}
	oh, ow := outDim(h, pt+pb, kh, sh), outDim(w, pl+pr, kw, sw)
	out := NewFloat(b, c, oh, ow)
	for p := 0; p < b*c; p++ {
		src := x.F[p*h*w : (p+1)*h*w]
		dst := out.F[p*oh*ow : (p+1)*oh*ow]
		for oy := 0; oy < oh; oy++ {
			for ox := 0; ox < ow; ox++ {
				best := float32(math.Inf(-1))
				for ky := 0; ky < kh; ky++ {
					iy := oy*sh + ky - pt
					if iy < 0 || iy >= h {
						continue
					}
					for kx := 0; kx < kw; kx++ {
						ix := ox*sw + kx - pl
						if ix >= 0 && ix < w && src[iy*w+ix] > best {
							best = src[iy*w+ix]
						}
					}
				}
				dst[oy*ow+ox] = best
			}
		}
	}
	return out, nil
}

// opResize supports what YuNet's feature pyramid uses: nearest mode, asymmetric coordinates, floor rounding, with
// either scales (input 2) or sizes (input 3) on the last two axes.
func opResize(n Node, in []*Tensor) (*Tensor, error) {
	x := in[0]
	if len(x.Shape) != 4 {
		return nil, fmt.Errorf("resize %s: input must be 4-D", n.Name)
	}
	if m := n.Attrs["mode"].S; m != "" && m != "nearest" {
		return nil, fmt.Errorf("resize %s: mode %q is not supported", n.Name, m)
	}
	if ct := n.Attrs["coordinate_transformation_mode"].S; ct != "" && ct != "asymmetric" {
		return nil, fmt.Errorf("resize %s: coordinate mode %q is not supported", n.Name, ct)
	}
	if nm := n.Attrs["nearest_mode"].S; nm != "" && nm != "floor" {
		return nil, fmt.Errorf("resize %s: nearest mode %q is not supported", n.Name, nm)
	}
	h, w := x.Shape[2], x.Shape[3]
	var oh, ow int
	var sy, sx float64
	if sizes := input(in, 3); sizes != nil && sizes.Len() == 4 {
		s := sizes.ints()
		oh, ow = int(s[2]), int(s[3])
		sy, sx = float64(oh)/float64(h), float64(ow)/float64(w)
	} else if scales := input(in, 2); scales != nil && scales.Len() == 4 {
		if scales.F[0] != 1 || scales.F[1] != 1 {
			return nil, fmt.Errorf("resize %s: only the spatial axes may be scaled", n.Name)
		}
		sy, sx = float64(scales.F[2]), float64(scales.F[3])
		oh, ow = int(math.Floor(float64(h)*sy)), int(math.Floor(float64(w)*sx))
	} else {
		return nil, fmt.Errorf("resize %s: needs scales or sizes", n.Name)
	}
	out := NewFloat(x.Shape[0], x.Shape[1], oh, ow)
	cols := make([]int, ow)
	for ox := range cols {
		cols[ox] = min(int(math.Floor(float64(ox)/sx)), w-1)
	}
	for p := 0; p < x.Shape[0]*x.Shape[1]; p++ {
		src := x.F[p*h*w : (p+1)*h*w]
		dst := out.F[p*oh*ow : (p+1)*oh*ow]
		for oy := 0; oy < oh; oy++ {
			iy := min(int(math.Floor(float64(oy)/sy)), h-1)
			row := src[iy*w : (iy+1)*w]
			for ox, ix := range cols {
				dst[oy*ow+ox] = row[ix]
			}
		}
	}
	return out, nil
}

func opTranspose(n Node, in []*Tensor) (*Tensor, error) {
	x := in[0]
	rank := len(x.Shape)
	perm := make([]int, rank)
	if p := n.Attrs["perm"].Ints; len(p) == rank {
		for i, v := range p {
			perm[i] = int(v)
		}
	} else {
		for i := range perm {
			perm[i] = rank - 1 - i
		}
	}
	shape := make([]int, rank)
	for i, p := range perm {
		if p < 0 || p >= rank {
			return nil, fmt.Errorf("transpose %s: bad perm %v", n.Name, perm)
		}
		shape[i] = x.Shape[p]
	}
	src := strides(x.Shape)
	step := make([]int, rank) // input stride of each output axis
	for i, p := range perm {
		step[i] = src[p]
	}
	out := NewFloat(shape...)
	idx := make([]int, rank)
	off := 0
	for i := range out.F {
		out.F[i] = x.F[off]
		for d := rank - 1; d >= 0; d-- {
			idx[d]++
			off += step[d]
			if idx[d] < shape[d] {
				break
			}
			off -= step[d] * shape[d]
			idx[d] = 0
		}
	}
	return out, nil
}

// opReshape shares the data: tensors are never written after they are made.
func opReshape(n Node, in []*Tensor) (*Tensor, error) {
	x := in[0]
	if len(in) < 2 || in[1] == nil {
		return nil, fmt.Errorf("reshape %s: needs a shape", n.Name)
	}
	want := in[1].ints()
	shape := make([]int, len(want))
	unknown, known := -1, 1
	for i, d := range want {
		switch {
		case d == -1:
			if unknown >= 0 {
				return nil, fmt.Errorf("reshape %s: two -1 dimensions", n.Name)
			}
			unknown = i
			continue
		case d == 0 && i < len(x.Shape):
			shape[i] = x.Shape[i]
		default:
			shape[i] = int(d)
		}
		known *= shape[i]
	}
	if unknown >= 0 {
		if known == 0 || x.Len()%known != 0 {
			return nil, fmt.Errorf("reshape %s: %v does not fit %v", n.Name, x.Shape, want)
		}
		shape[unknown] = x.Len() / known
	}
	if sizeOf(shape) != x.Len() {
		return nil, fmt.Errorf("reshape %s: %v does not fit %v", n.Name, x.Shape, want)
	}
	return &Tensor{Shape: shape, F: x.F, I: x.I, Int: x.Int}, nil
}

func opFlatten(n Node, in []*Tensor) (*Tensor, error) {
	x := in[0]
	axis := 1
	if a, ok := n.Attrs["axis"]; ok {
		axis = int(a.I)
	}
	if axis < 0 {
		axis += len(x.Shape)
	}
	if axis < 0 || axis > len(x.Shape) {
		return nil, fmt.Errorf("flatten %s: axis out of range", n.Name)
	}
	return &Tensor{Shape: []int{sizeOf(x.Shape[:axis]), sizeOf(x.Shape[axis:])}, F: x.F}, nil
}
