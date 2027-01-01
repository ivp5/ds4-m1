# Direction provenance

Source: https://huggingface.co/CBNCBN/DeepSeek-V4.1-Flash-1214-oQ2.5h-lessthink-lora, revision `5880ba2b797d0eaaab09cfc9a1cb44fb165b55ef`. The model card declares the MIT license. The direction SHA-256 is `7c1eda9c3ec432778ca471be690b036a769a768778899c52da3fa46a75227473`.

The card describes removing `r rᵀ` from residual writers. `build_adapter.py` casts the supplied vector to FP32, asserts its norm differs from one by less than 1e-4, and uses A = rᵀW and B = −r. It does not normalize a non-unit vector. `bake.py` also casts to FP32 and projects embedding rows along their width axis and matrix output rows along axis zero. It leaves the first `hc * d` Engram rows alone and projects the remaining value rows. DSpark layers are not edited. This matches the card's target description. The card's term “three tensors” refers to embedding and two Engram tensors that require baking in addition to its adapter. The bake script applies quantization-grid rounding for some weights, so native output projection is equivalent before rounding rather than bit-identical.

The converter enforces the adapter's norm assertion, allows singleton dimensions around width 5,120, and writes little-endian FP32 without renormalizing. The sidecar records both digests and the observed norms. Installation requires both the vector and its JSON sidecar.

Downloads must match the pinned source SHA-256 above. With `--input`, an
identical local copy retains the release URL and revision. For any other
valid input the sidecar records `source_kind` as `local`, leaves the URL and
revision null and omits the file path.
