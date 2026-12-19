// Package faces is Compass's face pipeline (YuNet detection, SFace alignment and embedding, in the pure-Go ONNX
// interpreter in onnx/). Compass owns it; Drift calls POST /v1/faces and stores the result.
// What binds the two is the models (YuNet-2023mar and SFace-2021dec) and the wire format of an embedding
// (128 unit-length floats, little-endian float32 in base64): faces Drift has stored stay valid only while both
// stay as they are (the parity rule in docs/api.md). Change the models or the format only together with Drift.
package faces
