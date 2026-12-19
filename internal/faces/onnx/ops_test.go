// @file ops_test.go
// @description Unit tests of every operator of the inference engine on small hand-made tensors, the convolution paths against a naive reference, and a benchmark of the 1×1 convolution (the hot path).
// Used by: go test.
package onnx

import (
	"math"
	"math/rand"
	"testing"
)

func approx(t *testing.T, got, want []float32, tol float32) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("got %d values, want %d: %v vs %v", len(got), len(want), got, want)
	}
	for i := range got {
		if d := got[i] - want[i]; d > tol || d < -tol || math.IsNaN(float64(got[i])) {
			t.Fatalf("value %d: got %v, want %v (all: %v)", i, got[i], want[i], got)
		}
	}
}

func shapeIs(t *testing.T, got []int, want ...int) {
	t.Helper()
	if !sameShape(got, want) {
		t.Fatalf("shape %v, want %v", got, want)
	}
}

func run(t *testing.T, op string, attrs map[string]Attr, in ...*Tensor) *Tensor {
	t.Helper()
	if attrs == nil {
		attrs = map[string]Attr{}
	}
	out, err := ops[op](Node{Name: "n", OpType: op, Attrs: attrs}, in)
	if err != nil {
		t.Fatalf("%s: %v", op, err)
	}
	return out
}

// naiveConv is the textbook definition, for checking the fast paths.
func naiveConv(x, w, b *Tensor, p convParams) *Tensor {
	n, c, h, wd := x.Shape[0], x.Shape[1], x.Shape[2], x.Shape[3]
	m, cg := w.Shape[0], w.Shape[1]
	oh := (h+p.padT+p.padB-p.kh)/p.sh + 1
	ow := (wd+p.padL+p.padR-p.kw)/p.sw + 1
	out := NewFloat(n, m, oh, ow)
	mg := m / p.group
	for bi := 0; bi < n; bi++ {
		for oc := 0; oc < m; oc++ {
			g := oc / mg
			for oy := 0; oy < oh; oy++ {
				for ox := 0; ox < ow; ox++ {
					var s float32
					if b != nil {
						s = b.F[oc]
					}
					for ic := 0; ic < cg; ic++ {
						for ky := 0; ky < p.kh; ky++ {
							for kx := 0; kx < p.kw; kx++ {
								iy, ix := oy*p.sh+ky-p.padT, ox*p.sw+kx-p.padL
								if iy < 0 || ix < 0 || iy >= h || ix >= wd {
									continue
								}
								s += w.F[((oc*cg+ic)*p.kh+ky)*p.kw+kx] * x.F[((bi*c+g*cg+ic)*h+iy)*wd+ix]
							}
						}
					}
					out.F[((bi*m+oc)*oh+oy)*ow+ox] = s
				}
			}
		}
	}
	return out
}

func random(r *rand.Rand, shape ...int) *Tensor {
	t := NewFloat(shape...)
	for i := range t.F {
		t.F[i] = r.Float32()*2 - 1
	}
	return t
}

func TestConvMatchesReference(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	cases := []struct {
		name        string
		c, m, group int
		k, s, pad   int
		h, w        int
		bias        bool
	}{
		{"1x1 matmul", 6, 5, 1, 1, 1, 0, 4, 7, true},
		{"3x3 padded", 3, 4, 1, 3, 1, 1, 6, 5, false},
		{"3x3 stride 2", 4, 8, 1, 3, 2, 1, 9, 8, true},
		{"depthwise", 6, 6, 6, 3, 1, 1, 5, 5, true},
		{"depthwise stride 2", 4, 4, 4, 3, 2, 1, 7, 6, false},
		{"grouped", 8, 4, 2, 3, 1, 1, 4, 4, true},
		{"1x1 stride 2", 3, 2, 1, 1, 2, 0, 5, 5, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			x := random(r, 2, tc.c, tc.h, tc.w)
			w := random(r, tc.m, tc.c/tc.group, tc.k, tc.k)
			var b *Tensor
			if tc.bias {
				b = random(r, tc.m)
			}
			attrs := map[string]Attr{
				"group":   {I: int64(tc.group)},
				"strides": {Ints: []int64{int64(tc.s), int64(tc.s)}},
				"pads":    {Ints: []int64{int64(tc.pad), int64(tc.pad), int64(tc.pad), int64(tc.pad)}},
			}
			in := []*Tensor{x, w}
			if b != nil {
				in = append(in, b)
			}
			got := run(t, "Conv", attrs, in...)
			p, _ := convAttrs(Node{Attrs: attrs}, w)
			want := naiveConv(x, w, b, p)
			shapeIs(t, got.Shape, want.Shape...)
			approx(t, got.F, want.F, 1e-4)
		})
	}
}

func TestConvRefusesDilation(t *testing.T) {
	w := NewFloat(1, 1, 3, 3)
	if _, err := ops["Conv"](Node{OpType: "Conv", Attrs: map[string]Attr{"dilations": {Ints: []int64{2, 2}}}}, []*Tensor{NewFloat(1, 1, 5, 5), w}); err == nil {
		t.Fatal("a dilated conv was accepted")
	}
}

func TestGemm(t *testing.T) {
	a := FromFloats([]float32{1, 2, 3, 4, 5, 6}, 2, 3)
	bT := FromFloats([]float32{1, 0, 1, 0, 1, 0}, 2, 3) // B' = transpose: [3x2]
	c := FromFloats([]float32{10, 20}, 2)
	got := run(t, "Gemm", map[string]Attr{"transB": {I: 1}, "alpha": {F: 1}, "beta": {F: 1}}, a, bT, c)
	shapeIs(t, got.Shape, 2, 2)
	approx(t, got.F, []float32{14, 22, 20, 25}, 1e-6)
	b := FromFloats([]float32{1, 0, 0, 1, 1, 0}, 3, 2)
	got = run(t, "Gemm", map[string]Attr{"alpha": {F: 2}, "beta": {F: 0}}, a, b, c)
	approx(t, got.F, []float32{8, 4, 20, 10}, 1e-6)
}

func TestBatchNorm(t *testing.T) {
	x := FromFloats([]float32{1, 2, 3, 4}, 1, 2, 1, 2)
	got := run(t, "BatchNormalization", map[string]Attr{"epsilon": {F: 0}},
		x, FromFloats([]float32{2, 1}, 2), FromFloats([]float32{0, 1}, 2), FromFloats([]float32{1, 3}, 2), FromFloats([]float32{4, 1}, 2))
	approx(t, got.F, []float32{0, 1, 1, 2}, 1e-6)
	// 2-D input (SFace's last layer): channels are axis 1.
	got = run(t, "BatchNormalization", map[string]Attr{"epsilon": {F: 0}},
		FromFloats([]float32{3, 5}, 1, 2), FromFloats([]float32{1, 1}, 2), FromFloats([]float32{0, 0}, 2), FromFloats([]float32{1, 1}, 2), FromFloats([]float32{1, 4}, 2))
	approx(t, got.F, []float32{2, 2}, 1e-6)
}

func TestActivations(t *testing.T) {
	x := FromFloats([]float32{-2, -0.5, 0, 3}, 4)
	approx(t, run(t, "Relu", nil, x).F, []float32{0, 0, 0, 3}, 0)
	approx(t, run(t, "Sigmoid", nil, FromFloats([]float32{0, 100, -100}, 3)).F, []float32{0.5, 1, 0}, 1e-6)
	// PRelu with a per-channel slope [C,1,1] over [1,C,H,W].
	px := FromFloats([]float32{-1, 2, -3, 4}, 1, 2, 1, 2)
	got := run(t, "PRelu", nil, px, FromFloats([]float32{0.5, 0.1}, 2, 1, 1))
	approx(t, got.F, []float32{-0.5, 2, -0.3, 4}, 1e-6)
	if d := run(t, "Dropout", nil, x); d != x {
		t.Fatal("dropout must pass its input through at inference")
	}
}

func TestBroadcastArithmetic(t *testing.T) {
	a := FromFloats([]float32{1, 2, 3, 4, 5, 6}, 2, 3)
	approx(t, run(t, "Add", nil, a, a).F, []float32{2, 4, 6, 8, 10, 12}, 0)
	approx(t, run(t, "Sub", nil, a, FromFloats([]float32{1}, 1)).F, []float32{0, 1, 2, 3, 4, 5}, 0)
	approx(t, run(t, "Mul", nil, a, FromFloats([]float32{1, 10, 100}, 3)).F, []float32{1, 20, 300, 4, 50, 600}, 0)
	got := run(t, "Add", nil, FromFloats([]float32{1, 2}, 2, 1), FromFloats([]float32{10, 20, 30}, 1, 3))
	shapeIs(t, got.Shape, 2, 3)
	approx(t, got.F, []float32{11, 21, 31, 12, 22, 32}, 0)
	if _, err := ops["Add"](Node{OpType: "Add"}, []*Tensor{NewFloat(2, 3), NewFloat(2, 2)}); err == nil {
		t.Fatal("shapes that do not broadcast were accepted")
	}
}

func TestMaxPool(t *testing.T) {
	x := FromFloats([]float32{
		1, 5, 2, 0,
		3, 4, 8, 1,
		0, 0, 1, 1,
		9, 0, 1, 7,
	}, 1, 1, 4, 4)
	got := run(t, "MaxPool", map[string]Attr{"kernel_shape": {Ints: []int64{2, 2}}, "strides": {Ints: []int64{2, 2}}}, x)
	shapeIs(t, got.Shape, 1, 1, 2, 2)
	approx(t, got.F, []float32{5, 8, 9, 7}, 0)
	// Padding never wins, even against negative values.
	neg := FromFloats([]float32{-1, -2, -3, -4}, 1, 1, 2, 2)
	got = run(t, "MaxPool", map[string]Attr{"kernel_shape": {Ints: []int64{2, 2}}, "pads": {Ints: []int64{1, 1, 0, 0}}}, neg)
	approx(t, got.F, []float32{-1, -1, -1, -1}, 0)
}

func TestResizeNearest(t *testing.T) {
	x := FromFloats([]float32{1, 2, 3, 4}, 1, 1, 2, 2)
	attrs := map[string]Attr{"mode": {S: "nearest"}, "coordinate_transformation_mode": {S: "asymmetric"}, "nearest_mode": {S: "floor"}}
	got := run(t, "Resize", attrs, x, NewFloat(0), FromFloats([]float32{1, 1, 2, 2}, 4))
	shapeIs(t, got.Shape, 1, 1, 4, 4)
	approx(t, got.F, []float32{1, 1, 2, 2, 1, 1, 2, 2, 3, 3, 4, 4, 3, 3, 4, 4}, 0)
	got = run(t, "Resize", attrs, x, nil, nil, FromInts([]int64{1, 1, 3, 2}, 4))
	shapeIs(t, got.Shape, 1, 1, 3, 2)
	if _, err := ops["Resize"](Node{OpType: "Resize", Attrs: map[string]Attr{"mode": {S: "linear"}}}, []*Tensor{x, nil, FromFloats([]float32{1, 1, 2, 2}, 4)}); err == nil {
		t.Fatal("linear resize was accepted")
	}
}

func TestTransposeReshapeFlatten(t *testing.T) {
	x := FromFloats([]float32{1, 2, 3, 4, 5, 6}, 1, 2, 1, 3) // N C H W
	tr := run(t, "Transpose", map[string]Attr{"perm": {Ints: []int64{0, 2, 3, 1}}}, x)
	shapeIs(t, tr.Shape, 1, 1, 3, 2)
	approx(t, tr.F, []float32{1, 4, 2, 5, 3, 6}, 0)
	rs := run(t, "Reshape", nil, tr, FromInts([]int64{1, -1, 2}, 3))
	shapeIs(t, rs.Shape, 1, 3, 2)
	rs = run(t, "Reshape", nil, tr, FromInts([]int64{0, 6}, 2))
	shapeIs(t, rs.Shape, 1, 6)
	if _, err := ops["Reshape"](Node{OpType: "Reshape"}, []*Tensor{tr, FromInts([]int64{4, -1}, 2)}); err == nil {
		t.Fatal("a reshape that does not fit was accepted")
	}
	fl := run(t, "Flatten", nil, x)
	shapeIs(t, fl.Shape, 1, 6)
	two := run(t, "Transpose", nil, FromFloats([]float32{1, 2, 3, 4, 5, 6}, 2, 3))
	shapeIs(t, two.Shape, 3, 2)
	approx(t, two.F, []float32{1, 4, 2, 5, 3, 6}, 0)
}

func BenchmarkConv1x1(b *testing.B) {
	r := rand.New(rand.NewSource(2))
	x, w := random(r, 1, 512, 7, 7), random(r, 512, 512, 1, 1)
	p := convParams{group: 1, kh: 1, kw: 1, sh: 1, sw: 1}
	for i := 0; i < b.N; i++ {
		if _, err := conv2d(x, w, nil, p); err != nil {
			b.Fatal(err)
		}
	}
}
