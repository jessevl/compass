// @file proto.go
// @description A minimal protobuf reader for ONNX model files: the wire format (varints, fixed32/64, length-delimited fields) and the parts of ModelProto the face models use (graph, nodes, attributes, initializers, inputs and outputs).
// Used by: model.go (Load).
//
// Hand-written so Compass needs no protobuf module. Field numbers follow onnx/onnx.proto (IR version 3 and later). Unknown
// fields are skipped, so a newer exporter's extra metadata does not break loading.
package onnx

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"slices"
)

// wire types of the protobuf encoding.
const (
	wireVarint  = 0
	wireFixed64 = 1
	wireBytes   = 2
	wireFixed32 = 5
)

var errTruncated = errors.New("onnx: truncated protobuf")

// reader walks the fields of one message.
type reader struct {
	b   []byte
	pos int
}

func (r *reader) done() bool { return r.pos >= len(r.b) }

func (r *reader) varint() (uint64, error) {
	v, n := binary.Uvarint(r.b[r.pos:])
	if n <= 0 {
		return 0, errTruncated
	}
	r.pos += n
	return v, nil
}

// next reads a field key: the field number and its wire type.
func (r *reader) next() (field int, wire int, err error) {
	k, err := r.varint()
	if err != nil {
		return 0, 0, err
	}
	return int(k >> 3), int(k & 7), nil
}

func (r *reader) bytes() ([]byte, error) {
	n, err := r.varint()
	if err != nil {
		return nil, err
	}
	if n > uint64(len(r.b)-r.pos) {
		return nil, errTruncated
	}
	out := r.b[r.pos : r.pos+int(n)]
	r.pos += int(n)
	return out, nil
}

func (r *reader) fixed32() (uint32, error) {
	if len(r.b)-r.pos < 4 {
		return 0, errTruncated
	}
	v := binary.LittleEndian.Uint32(r.b[r.pos:])
	r.pos += 4
	return v, nil
}

// skip passes over a field of the given wire type.
func (r *reader) skip(wire int) error {
	switch wire {
	case wireVarint:
		_, err := r.varint()
		return err
	case wireFixed64:
		if len(r.b)-r.pos < 8 {
			return errTruncated
		}
		r.pos += 8
	case wireBytes:
		_, err := r.bytes()
		return err
	case wireFixed32:
		if len(r.b)-r.pos < 4 {
			return errTruncated
		}
		r.pos += 4
	default:
		return fmt.Errorf("onnx: unsupported wire type %d", wire)
	}
	return nil
}

// ints reads a repeated int64 field, packed or not.
func (r *reader) ints(wire int, dst []int64) ([]int64, error) {
	if wire == wireVarint {
		v, err := r.varint()
		return append(dst, int64(v)), err
	}
	b, err := r.bytes()
	if err != nil {
		return dst, err
	}
	sub := reader{b: b}
	for !sub.done() {
		v, err := sub.varint()
		if err != nil {
			return dst, err
		}
		dst = append(dst, int64(v))
	}
	return dst, nil
}

// floats reads a repeated float field, packed or not.
func (r *reader) floats(wire int, dst []float32) ([]float32, error) {
	if wire == wireFixed32 {
		v, err := r.fixed32()
		return append(dst, math.Float32frombits(v)), err
	}
	b, err := r.bytes()
	if err != nil {
		return dst, err
	}
	if len(b)%4 != 0 {
		return dst, errTruncated
	}
	// Grow once: appending value by value doubles the slice, which for a 38 MB network allocated five times its size.
	dst = slices.Grow(dst, len(b)/4)
	for i := 0; i < len(b); i += 4 {
		dst = append(dst, math.Float32frombits(binary.LittleEndian.Uint32(b[i:])))
	}
	return dst, nil
}

// Node is one operator of the graph.
type Node struct {
	Name    string
	OpType  string
	Domain  string
	Inputs  []string
	Outputs []string
	Attrs   map[string]Attr
}

// Attr is an attribute of a node. Only the kinds the face models use are kept.
type Attr struct {
	F      float32
	I      int64
	S      string
	T      *Tensor
	Floats []float32
	Ints   []int64
}

// graphProto is the decoded GraphProto.
type graphProto struct {
	Nodes        []Node
	Initializers map[string]*Tensor
	Inputs       []valueInfo
	Outputs      []valueInfo
}

type valueInfo struct {
	Name  string
	Shape []int64 // -1 for a symbolic dimension
}

// parseModel decodes a ModelProto and returns its graph and default-domain opset.
func parseModel(b []byte) (*graphProto, int64, error) {
	r := reader{b: b}
	var g *graphProto
	var opset int64
	for !r.done() {
		f, w, err := r.next()
		if err != nil {
			return nil, 0, err
		}
		switch {
		case f == 7 && w == wireBytes:
			sub, err := r.bytes()
			if err != nil {
				return nil, 0, err
			}
			if g, err = parseGraph(sub); err != nil {
				return nil, 0, err
			}
		case f == 8 && w == wireBytes:
			sub, err := r.bytes()
			if err != nil {
				return nil, 0, err
			}
			domain, version, err := parseOpset(sub)
			if err != nil {
				return nil, 0, err
			}
			if domain == "" || domain == "ai.onnx" {
				opset = version
			}
		default:
			if err := r.skip(w); err != nil {
				return nil, 0, err
			}
		}
	}
	if g == nil {
		return nil, 0, errors.New("onnx: the model has no graph")
	}
	return g, opset, nil
}

func parseOpset(b []byte) (string, int64, error) {
	r := reader{b: b}
	var domain string
	var version int64
	for !r.done() {
		f, w, err := r.next()
		if err != nil {
			return "", 0, err
		}
		switch {
		case f == 1 && w == wireBytes:
			s, err := r.bytes()
			if err != nil {
				return "", 0, err
			}
			domain = string(s)
		case f == 2 && w == wireVarint:
			v, err := r.varint()
			if err != nil {
				return "", 0, err
			}
			version = int64(v)
		default:
			if err := r.skip(w); err != nil {
				return "", 0, err
			}
		}
	}
	return domain, version, nil
}

func parseGraph(b []byte) (*graphProto, error) {
	g := &graphProto{Initializers: map[string]*Tensor{}}
	r := reader{b: b}
	for !r.done() {
		f, w, err := r.next()
		if err != nil {
			return nil, err
		}
		if w != wireBytes || (f != 1 && f != 5 && f != 11 && f != 12) {
			if err := r.skip(w); err != nil {
				return nil, err
			}
			continue
		}
		sub, err := r.bytes()
		if err != nil {
			return nil, err
		}
		switch f {
		case 1:
			n, err := parseNode(sub)
			if err != nil {
				return nil, err
			}
			g.Nodes = append(g.Nodes, n)
		case 5:
			t, name, err := parseTensor(sub)
			if err != nil {
				return nil, err
			}
			g.Initializers[name] = t
		case 11, 12:
			v, err := parseValueInfo(sub)
			if err != nil {
				return nil, err
			}
			if f == 11 {
				g.Inputs = append(g.Inputs, v)
			} else {
				g.Outputs = append(g.Outputs, v)
			}
		}
	}
	return g, nil
}

func parseNode(b []byte) (Node, error) {
	n := Node{Attrs: map[string]Attr{}}
	r := reader{b: b}
	for !r.done() {
		f, w, err := r.next()
		if err != nil {
			return n, err
		}
		if w != wireBytes {
			if err := r.skip(w); err != nil {
				return n, err
			}
			continue
		}
		sub, err := r.bytes()
		if err != nil {
			return n, err
		}
		switch f {
		case 1:
			n.Inputs = append(n.Inputs, string(sub))
		case 2:
			n.Outputs = append(n.Outputs, string(sub))
		case 3:
			n.Name = string(sub)
		case 4:
			n.OpType = string(sub)
		case 7:
			n.Domain = string(sub)
		case 5:
			name, a, err := parseAttr(sub)
			if err != nil {
				return n, fmt.Errorf("node %s: %w", n.Name, err)
			}
			n.Attrs[name] = a
		}
	}
	return n, nil
}

func parseAttr(b []byte) (string, Attr, error) {
	var a Attr
	var name string
	r := reader{b: b}
	for !r.done() {
		f, w, err := r.next()
		if err != nil {
			return "", a, err
		}
		switch {
		case f == 1 && w == wireBytes:
			s, err := r.bytes()
			if err != nil {
				return "", a, err
			}
			name = string(s)
		case f == 2 && w == wireFixed32:
			v, err := r.fixed32()
			if err != nil {
				return "", a, err
			}
			a.F = math.Float32frombits(v)
		case f == 3 && w == wireVarint:
			v, err := r.varint()
			if err != nil {
				return "", a, err
			}
			a.I = int64(v)
		case f == 4 && w == wireBytes:
			s, err := r.bytes()
			if err != nil {
				return "", a, err
			}
			a.S = string(s)
		case f == 5 && w == wireBytes:
			s, err := r.bytes()
			if err != nil {
				return "", a, err
			}
			if a.T, _, err = parseTensor(s); err != nil {
				return "", a, err
			}
		case f == 7:
			if a.Floats, err = r.floats(w, a.Floats); err != nil {
				return "", a, err
			}
		case f == 8:
			if a.Ints, err = r.ints(w, a.Ints); err != nil {
				return "", a, err
			}
		default:
			if err := r.skip(w); err != nil {
				return "", a, err
			}
		}
	}
	return name, a, nil
}

// ONNX TensorProto data types the face models use.
const (
	dtFloat = 1
	dtInt32 = 6
	dtInt64 = 7
)

func parseTensor(b []byte) (*Tensor, string, error) {
	var dims, i64 []int64
	var f32 []float32
	var raw []byte
	var name string
	var dtype int64
	r := reader{b: b}
	for !r.done() {
		f, w, err := r.next()
		if err != nil {
			return nil, "", err
		}
		switch {
		case f == 1:
			if dims, err = r.ints(w, dims); err != nil {
				return nil, "", err
			}
		case f == 2 && w == wireVarint:
			v, err := r.varint()
			if err != nil {
				return nil, "", err
			}
			dtype = int64(v)
		case f == 4:
			if f32, err = r.floats(w, f32); err != nil {
				return nil, "", err
			}
		case f == 5 || f == 7:
			if i64, err = r.ints(w, i64); err != nil {
				return nil, "", err
			}
		case f == 8 && w == wireBytes:
			s, err := r.bytes()
			if err != nil {
				return nil, "", err
			}
			name = string(s)
		case f == 9 && w == wireBytes:
			if raw, err = r.bytes(); err != nil {
				return nil, "", err
			}
		default:
			if err := r.skip(w); err != nil {
				return nil, "", err
			}
		}
	}
	shape := make([]int, len(dims))
	n := 1
	for i, d := range dims {
		shape[i] = int(d)
		n *= int(d)
	}
	t := &Tensor{Shape: shape}
	switch dtype {
	case dtFloat:
		if raw != nil {
			if len(raw) != 4*n {
				return nil, "", fmt.Errorf("onnx: tensor %s has %d raw bytes for %d floats", name, len(raw), n)
			}
			f32 = make([]float32, n)
			for i := range f32 {
				f32[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[4*i:]))
			}
		}
		if len(f32) != n {
			return nil, "", fmt.Errorf("onnx: tensor %s has %d floats, shape needs %d", name, len(f32), n)
		}
		t.F = f32
	case dtInt64, dtInt32:
		if raw != nil {
			size := 8
			if dtype == dtInt32 {
				size = 4
			}
			if len(raw) != size*n {
				return nil, "", fmt.Errorf("onnx: tensor %s has %d raw bytes for %d ints", name, len(raw), n)
			}
			i64 = make([]int64, n)
			for i := range i64 {
				if size == 8 {
					i64[i] = int64(binary.LittleEndian.Uint64(raw[8*i:]))
				} else {
					i64[i] = int64(int32(binary.LittleEndian.Uint32(raw[4*i:])))
				}
			}
		}
		if len(i64) != n {
			return nil, "", fmt.Errorf("onnx: tensor %s has %d ints, shape needs %d", name, len(i64), n)
		}
		t.I = i64
		t.Int = true
	default:
		return nil, "", fmt.Errorf("onnx: tensor %s has unsupported data type %d", name, dtype)
	}
	return t, name, nil
}

func parseValueInfo(b []byte) (valueInfo, error) {
	var v valueInfo
	r := reader{b: b}
	for !r.done() {
		f, w, err := r.next()
		if err != nil {
			return v, err
		}
		switch {
		case f == 1 && w == wireBytes:
			s, err := r.bytes()
			if err != nil {
				return v, err
			}
			v.Name = string(s)
		case f == 2 && w == wireBytes:
			s, err := r.bytes()
			if err != nil {
				return v, err
			}
			if v.Shape, err = parseTypeShape(s); err != nil {
				return v, err
			}
		default:
			if err := r.skip(w); err != nil {
				return v, err
			}
		}
	}
	return v, nil
}

// parseTypeShape reads TypeProto.tensor_type.shape; symbolic dimensions become -1.
func parseTypeShape(b []byte) ([]int64, error) {
	tensorType, err := subField(b, 1)
	if err != nil || tensorType == nil {
		return nil, err
	}
	shape, err := subField(tensorType, 2)
	if err != nil || shape == nil {
		return nil, err
	}
	var out []int64
	r := reader{b: shape}
	for !r.done() {
		f, w, err := r.next()
		if err != nil {
			return nil, err
		}
		if f != 1 || w != wireBytes {
			if err := r.skip(w); err != nil {
				return nil, err
			}
			continue
		}
		dim, err := r.bytes()
		if err != nil {
			return nil, err
		}
		d := int64(-1)
		dr := reader{b: dim}
		for !dr.done() {
			df, dw, err := dr.next()
			if err != nil {
				return nil, err
			}
			if df == 1 && dw == wireVarint {
				v, err := dr.varint()
				if err != nil {
					return nil, err
				}
				d = int64(v)
			} else if err := dr.skip(dw); err != nil {
				return nil, err
			}
		}
		out = append(out, d)
	}
	return out, nil
}

// subField returns the bytes of the first length-delimited field with the number, or nil.
func subField(b []byte, field int) ([]byte, error) {
	r := reader{b: b}
	for !r.done() {
		f, w, err := r.next()
		if err != nil {
			return nil, err
		}
		if f == field && w == wireBytes {
			return r.bytes()
		}
		if err := r.skip(w); err != nil {
			return nil, err
		}
	}
	return nil, nil
}
