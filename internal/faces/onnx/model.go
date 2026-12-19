// @file model.go
// @description Loads an ONNX model (graph, weights, opset) and runs it: nodes in file order, constants shared, intermediate tensors dropped after their last use. At load time a BatchNormalization that follows a Conv is folded into the Conv's weights and bias.
// Used by: internal/faces (the YuNet detector and the SFace embedder).
//
// This is not a general ONNX runtime: Load refuses a model that uses an operator outside ops.go, so a changed model
// in the pack fails loudly at install time instead of producing wrong faces.
package onnx

import (
	"errors"
	"fmt"
	"os"
	"sort"
)

// Model is a loaded graph. Run may be called from several goroutines at once.
type Model struct {
	nodes   []Node
	consts  map[string]*Tensor
	inputs  []valueInfo
	outputs []string
	lastUse map[string]int
	// Opset is the default-domain opset the model was exported with.
	Opset int64
}

// Load reads a model file.
func Load(path string) (*Model, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read model %s: %w", path, err)
	}
	m, err := Parse(b)
	if err != nil {
		return nil, fmt.Errorf("load model %s: %w", path, err)
	}
	return m, nil
}

// Parse decodes a model from its bytes.
func Parse(b []byte) (*Model, error) {
	g, opset, err := parseModel(b)
	if err != nil {
		return nil, err
	}
	m := &Model{nodes: g.Nodes, consts: g.Initializers, Opset: opset}
	for _, v := range g.Inputs {
		if _, isConst := m.consts[v.Name]; !isConst { // old exporters list weights as inputs too
			m.inputs = append(m.inputs, v)
		}
	}
	for _, v := range g.Outputs {
		m.outputs = append(m.outputs, v.Name)
	}
	var unsupported []string
	for _, n := range m.nodes {
		if n.Domain != "" && n.Domain != "ai.onnx" {
			unsupported = append(unsupported, n.Domain+"."+n.OpType)
		} else if _, ok := ops[n.OpType]; !ok {
			unsupported = append(unsupported, n.OpType)
		}
	}
	if len(unsupported) > 0 {
		sort.Strings(unsupported)
		return nil, fmt.Errorf("onnx: unsupported operators %v", unsupported)
	}
	m.foldBatchNorm()
	m.dropUnusedConsts()
	m.lastUse = map[string]int{}
	for i, n := range m.nodes {
		for _, in := range n.Inputs {
			m.lastUse[in] = i
		}
	}
	return m, nil
}

// InputNames are the graph inputs that are not weights.
func (m *Model) InputNames() []string {
	out := make([]string, len(m.inputs))
	for i, v := range m.inputs {
		out[i] = v.Name
	}
	return out
}

// OutputNames are the graph outputs.
func (m *Model) OutputNames() []string { return append([]string(nil), m.outputs...) }

// foldBatchNorm merges Conv -> BatchNormalization pairs (the conv output used by nothing else) into one Conv with
// scaled weights and a bias, which saves a pass over every activation of MobileFaceNet-style networks.
func (m *Model) foldBatchNorm() {
	uses := map[string]int{}
	for _, n := range m.nodes {
		for _, in := range n.Inputs {
			uses[in]++
		}
	}
	for _, out := range m.outputs {
		uses[out]++
	}
	wUses := map[string]int{}
	for _, n := range m.nodes {
		if n.OpType == "Conv" && len(n.Inputs) > 1 {
			wUses[n.Inputs[1]] = uses[n.Inputs[1]]
		}
	}
	producer := map[string]int{}
	for i, n := range m.nodes {
		for _, o := range n.Outputs {
			producer[o] = i
		}
	}
	drop := map[int]bool{}
	for i, bn := range m.nodes {
		if bn.OpType != "BatchNormalization" || len(bn.Inputs) < 5 || len(bn.Outputs) != 1 {
			continue
		}
		ci, ok := producer[bn.Inputs[0]]
		if !ok || uses[bn.Inputs[0]] != 1 || m.nodes[ci].OpType != "Conv" {
			continue
		}
		conv := m.nodes[ci]
		w := m.consts[conv.Inputs[1]]
		params := make([]*Tensor, 4)
		for k := range params {
			params[k] = m.consts[bn.Inputs[k+1]]
		}
		if w == nil || params[0] == nil || params[1] == nil || params[2] == nil || params[3] == nil {
			continue
		}
		var bias *Tensor
		if len(conv.Inputs) > 2 && conv.Inputs[2] != "" {
			if bias = m.consts[conv.Inputs[2]]; bias == nil {
				continue
			}
		}
		eps := float32(1e-5)
		if a, ok := bn.Attrs["epsilon"]; ok {
			eps = a.F
		}
		scale, shift, err := bnCoefficients(params[0], params[1], params[2], params[3], eps)
		if err != nil || len(scale) != w.Shape[0] {
			continue
		}
		per := w.Len() / w.Shape[0]
		// A kernel only this Conv reads is scaled in place: a copy would hold the network twice while it loads.
		nw := w
		if wUses[conv.Inputs[1]] != 1 {
			nw = NewFloat(w.Shape...)
		}
		nb := NewFloat(w.Shape[0])
		for oc := range scale {
			for j := 0; j < per; j++ {
				nw.F[oc*per+j] = w.F[oc*per+j] * scale[oc]
			}
			b := float32(0)
			if bias != nil {
				b = bias.F[oc]
			}
			nb.F[oc] = b*scale[oc] + shift[oc]
		}
		wName, bName := conv.Name+"#folded_w", conv.Name+"#folded_b"
		m.consts[wName], m.consts[bName] = nw, nb
		conv.Inputs = []string{conv.Inputs[0], wName, bName}
		conv.Outputs = []string{bn.Outputs[0]}
		m.nodes[ci] = conv
		drop[i] = true
	}
	if len(drop) == 0 {
		return
	}
	kept := m.nodes[:0:0]
	for i, n := range m.nodes {
		if !drop[i] {
			kept = append(kept, n)
		}
	}
	m.nodes = kept
}

// dropUnusedConsts forgets initializers no node reads any more (the weights and statistics folded into a Conv): left
// in the map they would keep a second copy of most of the network resident.
func (m *Model) dropUnusedConsts() {
	used := map[string]bool{}
	for _, n := range m.nodes {
		for _, in := range n.Inputs {
			used[in] = true
		}
	}
	for _, o := range m.outputs {
		used[o] = true
	}
	for name := range m.consts {
		if !used[name] {
			delete(m.consts, name)
		}
	}
}

// Run evaluates the graph for the inputs and returns every graph output.
func (m *Model) Run(inputs map[string]*Tensor) (map[string]*Tensor, error) {
	vals := make(map[string]*Tensor, len(inputs)+len(m.nodes))
	for _, v := range m.inputs {
		t, ok := inputs[v.Name]
		if !ok {
			return nil, fmt.Errorf("onnx: missing input %s", v.Name)
		}
		if len(v.Shape) != 0 && len(v.Shape) != len(t.Shape) {
			return nil, fmt.Errorf("onnx: input %s has rank %d, the model wants %d", v.Name, len(t.Shape), len(v.Shape))
		}
		vals[v.Name] = t
	}
	keep := map[string]bool{}
	for _, o := range m.outputs {
		keep[o] = true
	}
	// Buffers go back to the free list when the last tensor sharing them is dropped (Reshape, Flatten and Dropout share
	// the data of their input). Inputs and weights are never recycled.
	foreign := map[*float32]bool{}
	for _, t := range inputs {
		if len(t.F) > 0 {
			foreign[&t.F[0]] = true
		}
	}
	for _, t := range m.consts {
		if len(t.F) > 0 {
			foreign[&t.F[0]] = true
		}
	}
	refs := map[*float32]int{}
	owner := map[*float32][]float32{}
	args := make([]*Tensor, 0, 5)
	for i, n := range m.nodes {
		args = args[:0]
		for _, name := range n.Inputs {
			if name == "" {
				args = append(args, nil)
				continue
			}
			t, ok := vals[name]
			if !ok {
				t, ok = m.consts[name]
			}
			if !ok {
				return nil, fmt.Errorf("onnx: node %s (%s) reads %s before it exists", n.Name, n.OpType, name)
			}
			args = append(args, t)
		}
		out, err := ops[n.OpType](n, args)
		if err != nil {
			return nil, err
		}
		if len(n.Outputs) == 0 {
			return nil, errors.New("onnx: node without outputs")
		}
		vals[n.Outputs[0]] = out
		if len(out.F) > 0 && !foreign[&out.F[0]] {
			p := &out.F[0]
			if refs[p] == 0 {
				owner[p] = out.F
			}
			refs[p]++
		}
		for _, name := range n.Inputs {
			if m.lastUse[name] != i || keep[name] {
				continue
			}
			t, ok := vals[name]
			if !ok {
				continue
			}
			delete(vals, name)
			if len(t.F) > 0 && !foreign[&t.F[0]] {
				p := &t.F[0]
				if refs[p]--; refs[p] == 0 {
					putBuffer(owner[p])
					delete(owner, p)
				}
			}
		}
	}
	res := make(map[string]*Tensor, len(m.outputs))
	for _, o := range m.outputs {
		t, ok := vals[o]
		if !ok {
			return nil, fmt.Errorf("onnx: output %s was not computed", o)
		}
		res[o] = t
	}
	return res, nil
}
