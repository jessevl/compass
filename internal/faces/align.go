// @file align.go
// @description Face alignment: the similarity transform (rotation, uniform scale, shift) that maps the five detected landmarks onto SFace's 112×112 template, and the bilinear warp of the face into an RGB tensor.
// Used by: engine.go (Engine.Analyze).
//
// The template is OpenCV's FaceRecognizerSF::alignCrop (the ArcFace reference points). The transform is the
// least-squares fit without reflection, which is Umeyama's method for two dimensions in closed form.
package faces

import (
	"image"

	"compass/internal/faces/onnx"
)

// AlignedSize is the side of the aligned face SFace reads.
const AlignedSize = 112

// template are the landmark positions in the aligned face, in YuNet's landmark order.
var template = [10]float64{
	38.2946, 51.6963,
	73.5318, 51.5014,
	56.0252, 71.7366,
	41.5493, 92.3655,
	70.7299, 92.2041,
}

// Similarity maps a point p to (A·x − B·y + TX, B·x + A·y + TY).
type Similarity struct{ A, B, TX, TY float64 }

// Apply maps a point.
func (s Similarity) Apply(x, y float64) (float64, float64) {
	return s.A*x - s.B*y + s.TX, s.B*x + s.A*y + s.TY
}

// Invert returns the inverse transform; ok is false for a degenerate one.
func (s Similarity) Invert() (Similarity, bool) {
	d := s.A*s.A + s.B*s.B
	if d < 1e-12 {
		return Similarity{}, false
	}
	a, b := s.A/d, -s.B/d
	// x = a·(u−TX) − b·(v−TY), y = b·(u−TX) + a·(v−TY)
	return Similarity{A: a, B: b, TX: -(a*s.TX - b*s.TY), TY: -(b*s.TX + a*s.TY)}, true
}

// fitSimilarity is the least-squares similarity transform from src points to dst points (x, y pairs).
func fitSimilarity(src, dst []float64) (Similarity, bool) {
	n := len(src) / 2
	if n < 2 || len(dst) != len(src) {
		return Similarity{}, false
	}
	var msx, msy, mdx, mdy float64
	for i := 0; i < n; i++ {
		msx += src[2*i]
		msy += src[2*i+1]
		mdx += dst[2*i]
		mdy += dst[2*i+1]
	}
	fn := float64(n)
	msx, msy, mdx, mdy = msx/fn, msy/fn, mdx/fn, mdy/fn
	var a, b, ss float64
	for i := 0; i < n; i++ {
		px, py := src[2*i]-msx, src[2*i+1]-msy
		qx, qy := dst[2*i]-mdx, dst[2*i+1]-mdy
		a += px*qx + py*qy
		b += px*qy - py*qx
		ss += px*px + py*py
	}
	if ss < 1e-9 {
		return Similarity{}, false
	}
	s := Similarity{A: a / ss, B: b / ss}
	s.TX = mdx - (s.A*msx - s.B*msy)
	s.TY = mdy - (s.B*msx + s.A*msy)
	return s, true
}

// alignFace warps the face with the landmarks into a [1, 3, 112, 112] RGB tensor (0..255), sampling bilinearly and
// filling outside the image with black, as OpenCV's warpAffine does by default.
func alignFace(img image.Image, landmarks [10]float32) (*onnx.Tensor, bool) {
	src := make([]float64, 10)
	for i, v := range landmarks {
		src[i] = float64(v)
	}
	fwd, ok := fitSimilarity(src, template[:])
	if !ok {
		return nil, false
	}
	inv, ok := fwd.Invert()
	if !ok {
		return nil, false
	}
	b := img.Bounds()
	w, h := b.Dx(), b.Dy()
	t := onnx.NewFloat(1, 3, AlignedSize, AlignedSize)
	plane := AlignedSize * AlignedSize
	for v := 0; v < AlignedSize; v++ {
		for u := 0; u < AlignedSize; u++ {
			x, y := inv.Apply(float64(u), float64(v))
			r, g, bl := bilinear(img, b.Min.X, b.Min.Y, w, h, x, y)
			i := v*AlignedSize + u
			t.F[i], t.F[plane+i], t.F[2*plane+i] = r, g, bl
		}
	}
	return t, true
}

// bilinear samples the image at a fractional position; pixels outside count as black.
func bilinear(img image.Image, ox, oy, w, h int, x, y float64) (float32, float32, float32) {
	x0, y0 := int(floor(x)), int(floor(y))
	fx, fy := float32(x-float64(x0)), float32(y-float64(y0))
	var r, g, b float32
	for _, c := range [4]struct {
		dx, dy int
		wt     float32
	}{{0, 0, (1 - fx) * (1 - fy)}, {1, 0, fx * (1 - fy)}, {0, 1, (1 - fx) * fy}, {1, 1, fx * fy}} {
		px, py := x0+c.dx, y0+c.dy
		if c.wt == 0 || px < 0 || py < 0 || px >= w || py >= h {
			continue
		}
		pr, pg, pb := rgbAt(img, ox+px, oy+py)
		r += pr * c.wt
		g += pg * c.wt
		b += pb * c.wt
	}
	return r, g, b
}

func floor(v float64) float64 {
	i := float64(int64(v))
	if v < i {
		return i - 1
	}
	return i
}
