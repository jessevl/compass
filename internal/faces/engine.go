// @file engine.go
// @description The face engine: YuNet and SFace loaded from the installed `faces` pack, and Analyze, which turns an image into faces with boxes, landmarks, a quality and a unit embedding.
// Used by: internal/server (the faces task).
//
// One engine serves a server; Analyze holds a lock so face work never takes more than one core, whichever job asks.
package faces

import (
	"fmt"
	"image"
	"path/filepath"
	"sync"

	"compass/internal/faces/onnx"
)

// Model file names inside the pack.
const (
	DetectorFile = "face_detection_yunet_2023mar.onnx"
	EmbedderFile = "face_recognition_sface_2021dec.onnx"
)

// Engine runs detection and embedding.
type Engine struct {
	mu       sync.Mutex
	detector *onnx.Model
	embedder *onnx.Model
}

// LoadEngine reads both models from a directory and checks they are the graphs this code expects.
func LoadEngine(dir string) (*Engine, error) {
	det, err := onnx.Load(filepath.Join(dir, DetectorFile))
	if err != nil {
		return nil, err
	}
	emb, err := onnx.Load(filepath.Join(dir, EmbedderFile))
	if err != nil {
		return nil, err
	}
	if len(det.InputNames()) != 1 || det.InputNames()[0] != "input" {
		return nil, fmt.Errorf("the detector model has inputs %v, expected [input]", det.InputNames())
	}
	if len(emb.InputNames()) != 1 || emb.InputNames()[0] != "data" || len(emb.OutputNames()) != 1 {
		return nil, fmt.Errorf("the embedding model has inputs %v, expected [data]", emb.InputNames())
	}
	return &Engine{detector: det, embedder: emb}, nil
}

// Found is one analysed face. Box values are fractions of the image (0..1).
type Found struct {
	X, Y, W, H float64
	Landmarks  [10]float64 // fractions too
	Score      float32
	// Quality favours large, confident faces; clustering and the review queue use the better ones first.
	Quality   float32
	Embedding Embedding
}

// Analyze finds the faces of an image (the 768 px variant) and embeds each.
func (e *Engine) Analyze(img image.Image) ([]Found, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	dets, err := detect(e.detector, img)
	if err != nil {
		return nil, err
	}
	w, h := float64(img.Bounds().Dx()), float64(img.Bounds().Dy())
	out := make([]Found, 0, len(dets))
	for _, d := range dets {
		aligned, ok := alignFace(img, d.Landmarks)
		if !ok {
			continue
		}
		res, err := e.embedder.Run(map[string]*onnx.Tensor{"data": aligned})
		if err != nil {
			return nil, fmt.Errorf("run the embedding model: %w", err)
		}
		var vec []float32
		for _, t := range res {
			vec = t.F
		}
		emb, ok := normalize(vec)
		if !ok {
			continue
		}
		f := Found{X: float64(d.X) / w, Y: float64(d.Y) / h, W: float64(d.W) / w, H: float64(d.H) / h, Score: d.Score, Embedding: emb}
		for i := 0; i < 5; i++ {
			f.Landmarks[2*i] = float64(d.Landmarks[2*i]) / w
			f.Landmarks[2*i+1] = float64(d.Landmarks[2*i+1]) / h
		}
		size := min(d.W, d.H)
		f.Quality = d.Score * min(size/64, 1)
		out = append(out, f)
	}
	return out, nil
}
