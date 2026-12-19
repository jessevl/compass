// @file model_test.go
// @description Tests the ONNX reader and the graph runner on models encoded by hand: a Conv, BatchNormalization, Relu chain (folded and unfolded give the same answer), weights listed as inputs, raw and repeated tensor data, unsupported operators, and truncated files.
// Used by: go test.
package onnx

import (
	"encoding/binary"
	"math"
	"testing"
)

// pb is a tiny protobuf encoder for the tests.
type pb []byte

func (p pb) key(field, wire int) pb { return binary.AppendUvarint(p, uint64(field<<3|wire)) }
func (p pb) varint(field int, v int64) pb {
	return binary.AppendUvarint(p.key(field, wireVarint), uint64(v))
}
func (p pb) bytes(field int, b []byte) pb {
	return append(binary.AppendUvarint(p.key(field, wireBytes), uint64(len(b))), b...)
}
func (p pb) str(field int, s string) pb { return p.bytes(field, []byte(s)) }
func (p pb) f32(field int, v float32) pb {
	return binary.LittleEndian.AppendUint32(p.key(field, wireFixed32), math.Float32bits(v))
}

func tensorPB(name string, dims []int64, data []float32, raw bool) []byte {
	var t pb
	for _, d := range dims {
		t = t.varint(1, d)
	}
	t = t.varint(2, dtFloat).str(8, name)
	if raw {
		var b []byte
		for _, v := range data {
			b = binary.LittleEndian.AppendUint32(b, math.Float32bits(v))
		}
		return t.bytes(9, b)
	}
	var packed []byte
	for _, v := range data {
		packed = binary.LittleEndian.AppendUint32(packed, math.Float32bits(v))
	}
	return t.bytes(4, packed)
}

func nodePB(op string, in, out []string, attrs ...[]byte) []byte {
	var n pb
	for _, s := range in {
		n = n.str(1, s)
	}
	for _, s := range out {
		n = n.str(2, s)
	}
	n = n.str(3, op+"_node").str(4, op)
	for _, a := range attrs {
		n = n.bytes(5, a)
	}
	return n
}

func valueInfoPB(name string, dims ...int64) []byte {
	var shape pb
	for _, d := range dims {
		shape = shape.bytes(1, pb(nil).varint(1, d))
	}
	tensorType := pb(nil).varint(1, dtFloat).bytes(2, shape)
	return pb(nil).str(1, name).bytes(2, pb(nil).bytes(1, tensorType))
}

// testModel is x[1,2,2,2] -> Conv(1x1, 2->2, bias) -> BatchNormalization -> Relu -> y.
func testModel(op string) []byte {
	g := pb(nil).
		bytes(1, nodePB("Conv", []string{"x", "w", "b"}, []string{"c"}, pb(nil).str(1, "kernel_shape").bytes(8, []byte{1, 1}))).
		bytes(1, nodePB("BatchNormalization", []string{"c", "gamma", "beta", "mean", "var"}, []string{"n"}, pb(nil).str(1, "epsilon").f32(2, 0))).
		bytes(1, nodePB(op, []string{"n"}, []string{"y"})).
		bytes(5, tensorPB("w", []int64{2, 2, 1, 1}, []float32{1, 2, -1, 1}, true)).
		bytes(5, tensorPB("b", []int64{2}, []float32{0.5, -0.5}, false)).
		bytes(5, tensorPB("gamma", []int64{2}, []float32{2, 1}, false)).
		bytes(5, tensorPB("beta", []int64{2}, []float32{0, 1}, true)).
		bytes(5, tensorPB("mean", []int64{2}, []float32{1, 0}, false)).
		bytes(5, tensorPB("var", []int64{2}, []float32{4, 1}, false)).
		bytes(11, valueInfoPB("x", 1, 2, 2, 2)).
		bytes(11, valueInfoPB("w", 2, 2, 1, 1)). // old exporters list weights as inputs too
		bytes(12, valueInfoPB("y", 1, 2, 2, 2))
	opset := pb(nil).str(1, "").varint(2, 11)
	return pb(nil).varint(1, 6).str(2, "test").bytes(8, opset).bytes(7, g)
}

func TestParseAndRunFoldsBatchNorm(t *testing.T) {
	m, err := Parse(testModel("Relu"))
	if err != nil {
		t.Fatal(err)
	}
	if m.Opset != 11 {
		t.Fatalf("opset %d", m.Opset)
	}
	if got := m.InputNames(); len(got) != 1 || got[0] != "x" {
		t.Fatalf("inputs %v: weights must not count", got)
	}
	if len(m.nodes) != 2 {
		t.Fatalf("%d nodes after folding, want Conv and Relu", len(m.nodes))
	}
	x := FromFloats([]float32{1, 2, 3, 4, -1, 0, 1, 2}, 1, 2, 2, 2)
	out, err := m.Run(map[string]*Tensor{"x": x})
	if err != nil {
		t.Fatal(err)
	}
	// Unfolded by hand: conv, then (c-mean)/sqrt(var)*gamma+beta, then relu.
	w := FromFloats([]float32{1, 2, -1, 1}, 2, 2, 1, 1)
	c, _ := conv2d(x, w, FromFloats([]float32{0.5, -0.5}, 2), convParams{group: 1, kh: 1, kw: 1, sh: 1, sw: 1})
	want := make([]float32, 8)
	for i, v := range c.F {
		ch := i / 4
		n := []float32{(v - 1) / 2 * 2, (v-0)/1*1 + 1}[ch]
		want[i] = max(n, 0)
	}
	approx(t, out["y"].F, want, 1e-5)
	if _, err := m.Run(map[string]*Tensor{}); err == nil {
		t.Fatal("a missing input was accepted")
	}
}

func TestParseRefusesUnknownOps(t *testing.T) {
	if _, err := Parse(testModel("Softmax")); err == nil {
		t.Fatal("a model with an unsupported operator was accepted")
	}
}

func TestParseRejectsBrokenFiles(t *testing.T) {
	full := testModel("Relu")
	if _, err := Parse(full[:len(full)/2]); err == nil {
		t.Fatal("a truncated model was accepted")
	}
	if _, err := Parse(pb(nil).varint(1, 6)); err == nil {
		t.Fatal("a model without a graph was accepted")
	}
}
