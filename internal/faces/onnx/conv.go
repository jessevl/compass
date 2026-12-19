// @file conv.go
// @description The convolution of the inference engine: 2-D Conv with groups, strides, padding and an optional bias (dilation 1), with a matrix-multiply path for 1×1 kernels and row-wise kernels for the rest. Also Gemm.
// Used by: ops.go (the op table).
//
// Plain Go loops written so the compiler can drop bounds checks in the inner loop (a slice of the exact row length).
// The face models are small CNNs, so this is the hot path of a face scan.
package onnx

import (
	"fmt"
)

// convParams are the attributes of a Conv node.
type convParams struct {
	group            int
	kh, kw           int
	sh, sw           int
	padT, padL       int
	padB, padR       int
	dilated, autoPad bool
}

func convAttrs(n Node, w *Tensor) (convParams, error) {
	p := convParams{group: 1, sh: 1, sw: 1}
	if a, ok := n.Attrs["group"]; ok && a.I > 0 {
		p.group = int(a.I)
	}
	if len(w.Shape) != 4 {
		return p, fmt.Errorf("conv %s: only 2-D kernels are supported", n.Name)
	}
	p.kh, p.kw = w.Shape[2], w.Shape[3]
	if a, ok := n.Attrs["strides"]; ok && len(a.Ints) == 2 {
		p.sh, p.sw = int(a.Ints[0]), int(a.Ints[1])
	}
	if a, ok := n.Attrs["pads"]; ok && len(a.Ints) == 4 {
		p.padT, p.padL, p.padB, p.padR = int(a.Ints[0]), int(a.Ints[1]), int(a.Ints[2]), int(a.Ints[3])
	}
	if a, ok := n.Attrs["dilations"]; ok {
		for _, d := range a.Ints {
			if d != 1 {
				p.dilated = true
			}
		}
	}
	if a, ok := n.Attrs["auto_pad"]; ok && a.S != "" && a.S != "NOTSET" {
		p.autoPad = true
	}
	if p.dilated || p.autoPad {
		return p, fmt.Errorf("conv %s: dilation and auto_pad are not supported", n.Name)
	}
	return p, nil
}

// conv2d computes a grouped 2-D convolution of x [N, C, H, W] with w [M, C/group, kh, kw] and an optional bias [M].
func conv2d(x, w, bias *Tensor, p convParams) (*Tensor, error) {
	if len(x.Shape) != 4 {
		return nil, fmt.Errorf("conv: input must be 4-D, got %v", x.Shape)
	}
	n, c, h, wd := x.Shape[0], x.Shape[1], x.Shape[2], x.Shape[3]
	m, cg := w.Shape[0], w.Shape[1]
	if c != cg*p.group || m%p.group != 0 {
		return nil, fmt.Errorf("conv: %d input channels do not fit weights %v with %d groups", c, w.Shape, p.group)
	}
	if bias != nil && bias.Len() != m {
		return nil, fmt.Errorf("conv: bias has %d values for %d outputs", bias.Len(), m)
	}
	oh := (h+p.padT+p.padB-p.kh)/p.sh + 1
	ow := (wd+p.padL+p.padR-p.kw)/p.sw + 1
	if oh < 1 || ow < 1 {
		return nil, fmt.Errorf("conv: kernel larger than the padded input %v", x.Shape)
	}
	out := NewFloat(n, m, oh, ow)
	mg := m / p.group
	plane, oplane := h*wd, oh*ow
	for b := 0; b < n; b++ {
		for g := 0; g < p.group; g++ {
			for oc := g * mg; oc < (g+1)*mg; oc++ {
				dst := out.F[(b*m+oc)*oplane : (b*m+oc+1)*oplane]
				if bias != nil {
					bv := bias.F[oc]
					for i := range dst {
						dst[i] = bv
					}
				}
			}
			in := x.F[(b*c+g*cg)*plane : (b*c+(g+1)*cg)*plane]
			wts := w.F[g*mg*cg*p.kh*p.kw : (g+1)*mg*cg*p.kh*p.kw]
			o := out.F[(b*m+g*mg)*oplane : (b*m+(g+1)*mg)*oplane]
			if p.kh == 1 && p.kw == 1 && p.sh == 1 && p.sw == 1 && p.padT == 0 && p.padL == 0 && p.padB == 0 && p.padR == 0 {
				matmulAcc(o, wts, in, mg, cg, plane)
				continue
			}
			convGroup(o, wts, in, mg, cg, h, wd, oh, ow, p)
		}
	}
	return out, nil
}

// matmulAcc adds a [m×k] · b [k×n] to dst [m×n]. Four output rows share each pass over a row of b, so b is read a
// quarter as often, and n is walked in blocks that keep the four output rows in cache. (A 4×4 register tile was
// measured slower: Go keeps the sixteen sums in registers but the strided reads of b cost more than they save.)
func matmulAcc(dst, a, b []float32, m, k, n int) {
	const block = 512
	for j0 := 0; j0 < n; j0 += block {
		j1 := min(j0+block, n)
		i := 0
		for ; i+4 <= m; i += 4 {
			d0 := dst[i*n+j0 : i*n+j1]
			d1 := dst[(i+1)*n+j0 : (i+1)*n+j1]
			d2 := dst[(i+2)*n+j0 : (i+2)*n+j1]
			d3 := dst[(i+3)*n+j0 : (i+3)*n+j1]
			for kk := 0; kk < k; kk++ {
				a0, a1, a2, a3 := a[i*k+kk], a[(i+1)*k+kk], a[(i+2)*k+kk], a[(i+3)*k+kk]
				row := b[kk*n+j0 : kk*n+j1]
				d0, d1, d2, d3 := d0[:len(row)], d1[:len(row)], d2[:len(row)], d3[:len(row)]
				for j, v := range row {
					d0[j] += a0 * v
					d1[j] += a1 * v
					d2[j] += a2 * v
					d3[j] += a3 * v
				}
			}
		}
		for ; i < m; i++ {
			d := dst[i*n+j0 : i*n+j1]
			for kk := 0; kk < k; kk++ {
				av := a[i*k+kk]
				row := b[kk*n+j0 : kk*n+j1]
				d := d[:len(row)]
				for j, v := range row {
					d[j] += av * v
				}
			}
		}
	}
}

// convGroup is the general path: for each output channel, input channel and kernel tap, add a weighted input row
// to each output row it reaches, clipping the columns that would read the padding.
func convGroup(o, wts, in []float32, mg, cg, h, wd, oh, ow int, p convParams) {
	ksz := p.kh * p.kw
	for oc := 0; oc < mg; oc++ {
		dst := o[oc*oh*ow : (oc+1)*oh*ow]
		for ic := 0; ic < cg; ic++ {
			src := in[ic*h*wd : (ic+1)*h*wd]
			kern := wts[(oc*cg+ic)*ksz : (oc*cg+ic+1)*ksz]
			for ky := 0; ky < p.kh; ky++ {
				for kx := 0; kx < p.kw; kx++ {
					wv := kern[ky*p.kw+kx]
					if wv == 0 {
						continue
					}
					// Output columns whose input column ox*sw+kx-padL lies inside [0, wd).
					x0 := 0
					if d := p.padL - kx; d > 0 {
						x0 = (d + p.sw - 1) / p.sw
					}
					x1 := ow
					if lim := (wd - 1 + p.padL - kx); lim < 0 {
						continue
					} else if v := lim/p.sw + 1; v < x1 {
						x1 = v
					}
					if x0 >= x1 {
						continue
					}
					for oy := 0; oy < oh; oy++ {
						iy := oy*p.sh + ky - p.padT
						if iy < 0 || iy >= h {
							continue
						}
						drow := dst[oy*ow+x0 : oy*ow+x1]
						ix0 := x0*p.sw + kx - p.padL
						if p.sw == 1 {
							srow := src[iy*wd+ix0 : iy*wd+ix0+len(drow)]
							for j, v := range srow {
								drow[j] += wv * v
							}
							continue
						}
						srow := src[iy*wd:]
						for j := range drow {
							drow[j] += wv * srow[ix0+j*p.sw]
						}
					}
				}
			}
		}
	}
}

// gemm computes alpha·A'·B' + beta·C for 2-D A and B, with optional transposes and C broadcast over rows.
func gemm(a, b, c *Tensor, alpha, beta float32, transA, transB bool) (*Tensor, error) {
	if len(a.Shape) != 2 || len(b.Shape) != 2 {
		return nil, fmt.Errorf("gemm: inputs must be 2-D, got %v and %v", a.Shape, b.Shape)
	}
	m, k := a.Shape[0], a.Shape[1]
	if transA {
		m, k = k, m
	}
	kb, n := b.Shape[0], b.Shape[1]
	if transB {
		kb, n = n, kb
	}
	if k != kb {
		return nil, fmt.Errorf("gemm: inner sizes %d and %d differ", k, kb)
	}
	at := func(i, kk int) float32 {
		if transA {
			return a.F[kk*a.Shape[1]+i]
		}
		return a.F[i*k+kk]
	}
	out := NewFloat(m, n)
	for i := 0; i < m; i++ {
		for j := 0; j < n; j++ {
			var s float32
			if transB { // B is [n×k]: a dot product of two contiguous rows
				brow := b.F[j*k : (j+1)*k]
				if !transA {
					arow := a.F[i*k : (i+1)*k]
					arow = arow[:len(brow)]
					for kk, v := range brow {
						s += arow[kk] * v
					}
				} else {
					for kk, v := range brow {
						s += at(i, kk) * v
					}
				}
			} else {
				for kk := 0; kk < k; kk++ {
					s += at(i, kk) * b.F[kk*n+j]
				}
			}
			out.F[i*n+j] = alpha * s
		}
	}
	if c != nil && beta != 0 {
		switch {
		case c.Len() == 1:
			for i := range out.F {
				out.F[i] += beta * c.F[0]
			}
		case c.Len() == n:
			for i := 0; i < m; i++ {
				for j := 0; j < n; j++ {
					out.F[i*n+j] += beta * c.F[j]
				}
			}
		case c.Len() == m*n:
			for i := range out.F {
				out.F[i] += beta * c.F[i]
			}
		default:
			return nil, fmt.Errorf("gemm: C %v does not broadcast to [%d %d]", c.Shape, m, n)
		}
	}
	return out, nil
}
