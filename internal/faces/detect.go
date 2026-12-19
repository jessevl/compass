// @file detect.go
// @description Face detection with YuNet: the image as a BGR tensor padded to a multiple of 32, the decoding of the three output strides into boxes, five landmarks and a score, and non-maximum suppression.
// Used by: engine.go (Engine.Analyze).
//
// The decoding mirrors OpenCV's FaceDetectorYN (modules/objdetect/src/face_detect.cpp) for the 2023mar model: score
// = sqrt(cls·obj), box centre = (cell + offset)·stride, size = exp(v)·stride, landmarks = (cell + offset)·stride.
package faces

import (
	"fmt"
	"image"
	"image/color"
	"math"
	"sort"

	"compass/internal/faces/onnx"
)

// Detection is one face found in an image, in the image's pixels.
type Detection struct {
	X, Y, W, H float32
	// Landmarks are right eye, left eye, nose tip, right and left mouth corner (x, y pairs), in YuNet's order.
	Landmarks [10]float32
	Score     float32
}

// Detection settings. ScoreThreshold is OpenCV's demo default lowered a little: the review queue and clustering
// thresholds, not the detector, decide what becomes a person.
const (
	ScoreThreshold = 0.8
	nmsThreshold   = 0.3
	// MinFacePixels skips faces smaller than this on the 768 px variant: too small to recognise reliably.
	MinFacePixels = 24
	maxDetections = 64
)

var strideList = []int{8, 16, 32}

// bgrTensor writes the image into a [1, 3, ph, pw] tensor (B, G, R planes, 0..255) at the top left, zero padded.
func bgrTensor(img image.Image, pw, ph int) *onnx.Tensor {
	t := onnx.NewFloat(1, 3, ph, pw)
	b := img.Bounds()
	plane := pw * ph
	for y := 0; y < b.Dy() && y < ph; y++ {
		for x := 0; x < b.Dx() && x < pw; x++ {
			r, g, bl := rgbAt(img, b.Min.X+x, b.Min.Y+y)
			i := y*pw + x
			t.F[i] = bl
			t.F[plane+i] = g
			t.F[2*plane+i] = r
		}
	}
	return t
}

// rgbAt reads one pixel as 0..255 floats, with fast paths for the decoders' usual types.
func rgbAt(img image.Image, x, y int) (r, g, b float32) {
	switch m := img.(type) {
	case *image.RGBA:
		i := m.PixOffset(x, y)
		return float32(m.Pix[i]), float32(m.Pix[i+1]), float32(m.Pix[i+2])
	case *image.NRGBA:
		i := m.PixOffset(x, y)
		return float32(m.Pix[i]), float32(m.Pix[i+1]), float32(m.Pix[i+2])
	case *image.YCbCr:
		c := m.YCbCrAt(x, y)
		rr, gg, bb := color.YCbCrToRGB(c.Y, c.Cb, c.Cr)
		return float32(rr), float32(gg), float32(bb)
	}
	rr, gg, bb, _ := img.At(x, y).RGBA()
	return float32(rr >> 8), float32(gg >> 8), float32(bb >> 8)
}

// pad32 rounds a size up to the multiple of 32 YuNet's three strides need.
func pad32(v int) int { return (v + 31) / 32 * 32 }

// detect runs YuNet on the image and returns the faces above the threshold after suppression, largest score first.
func detect(model *onnx.Model, img image.Image) ([]Detection, error) {
	w, h := img.Bounds().Dx(), img.Bounds().Dy()
	if w < MinFacePixels || h < MinFacePixels {
		return nil, nil
	}
	pw, ph := pad32(w), pad32(h)
	out, err := model.Run(map[string]*onnx.Tensor{"input": bgrTensor(img, pw, ph)})
	if err != nil {
		return nil, fmt.Errorf("run the detector: %w", err)
	}
	var found []Detection
	for _, s := range strideList {
		cls, obj := out[fmt.Sprintf("cls_%d", s)], out[fmt.Sprintf("obj_%d", s)]
		bbox, kps := out[fmt.Sprintf("bbox_%d", s)], out[fmt.Sprintf("kps_%d", s)]
		if cls == nil || obj == nil || bbox == nil || kps == nil {
			return nil, fmt.Errorf("the detector has no outputs for stride %d", s)
		}
		found = append(found, decodeStride(cls.F, obj.F, bbox.F, kps.F, pw/s, ph/s, s, ScoreThreshold)...)
	}
	found = nms(found, nmsThreshold)
	kept := found[:0]
	for _, d := range found {
		// Clip to the image (the padding is not the photo) and drop faces too small to recognise.
		x1, y1 := max(d.X, 0), max(d.Y, 0)
		x2, y2 := min(d.X+d.W, float32(w)), min(d.Y+d.H, float32(h))
		if x2-x1 < MinFacePixels || y2-y1 < MinFacePixels {
			continue
		}
		d.X, d.Y, d.W, d.H = x1, y1, x2-x1, y2-y1
		kept = append(kept, d)
		if len(kept) == maxDetections {
			break
		}
	}
	return kept, nil
}

// decodeStride turns one stride's outputs into detections.
func decodeStride(cls, obj, bbox, kps []float32, cols, rows, stride int, threshold float32) []Detection {
	var out []Detection
	st := float32(stride)
	for r := 0; r < rows; r++ {
		for c := 0; c < cols; c++ {
			idx := r*cols + c
			if idx >= len(cls) || idx >= len(obj) || idx*4+3 >= len(bbox) || idx*10+9 >= len(kps) {
				return out
			}
			score := float32(math.Sqrt(float64(clamp01(cls[idx]) * clamp01(obj[idx]))))
			if score < threshold {
				continue
			}
			cx := (float32(c) + bbox[idx*4]) * st
			cy := (float32(r) + bbox[idx*4+1]) * st
			bw := float32(math.Exp(float64(bbox[idx*4+2]))) * st
			bh := float32(math.Exp(float64(bbox[idx*4+3]))) * st
			d := Detection{X: cx - bw/2, Y: cy - bh/2, W: bw, H: bh, Score: score}
			for n := 0; n < 5; n++ {
				d.Landmarks[2*n] = (kps[idx*10+2*n] + float32(c)) * st
				d.Landmarks[2*n+1] = (kps[idx*10+2*n+1] + float32(r)) * st
			}
			out = append(out, d)
		}
	}
	return out
}

func clamp01(v float32) float32 { return min(max(v, 0), 1) }

// nms keeps the best-scoring box of every group that overlaps by more than the IoU threshold.
func nms(in []Detection, threshold float32) []Detection {
	sort.SliceStable(in, func(i, j int) bool { return in[i].Score > in[j].Score })
	var out []Detection
	for _, d := range in {
		keep := true
		for _, k := range out {
			if iou(d, k) > threshold {
				keep = false
				break
			}
		}
		if keep {
			out = append(out, d)
		}
	}
	return out
}

func iou(a, b Detection) float32 {
	x1, y1 := max(a.X, b.X), max(a.Y, b.Y)
	x2, y2 := min(a.X+a.W, b.X+b.W), min(a.Y+a.H, b.Y+b.H)
	if x2 <= x1 || y2 <= y1 {
		return 0
	}
	inter := (x2 - x1) * (y2 - y1)
	return inter / (a.W*a.H + b.W*b.H - inter)
}
