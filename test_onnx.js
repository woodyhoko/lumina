const fs = require('fs');
const ort = require('onnxruntime-node');

(async () => {
  try {
    const part1 = fs.readFileSync('models/fgaesq_fp16.onnx.part1');
    const part2 = fs.readFileSync('models/fgaesq_fp16.onnx.part2');
    const totalLen = part1.length + part2.length;
    const modelBuf = new Uint8Array(totalLen);
    modelBuf.set(part1, 0);
    modelBuf.set(part2, part1.length);

    console.log("Creating session...");
    const session = await ort.InferenceSession.create(modelBuf.buffer);

    // load fixtures
    const patchesBuf = fs.readFileSync('tests/fixtures/fixture_gradient_patches.f32');
    const posBuf = fs.readFileSync('tests/fixtures/fixture_gradient_pos.f32');
    const maskBuf = fs.readFileSync('tests/fixtures/fixture_gradient_mask.i64');
    
    // The buffers might have headers if they are not raw arrays, but fetchF32 in the test just uses arrayBuffer.
    const patches = new Float32Array(patchesBuf.buffer, patchesBuf.byteOffset, patchesBuf.byteLength / 4);
    const pos = new Float32Array(posBuf.buffer, posBuf.byteOffset, posBuf.byteLength / 4);
    const mask = new BigInt64Array(maskBuf.buffer, maskBuf.byteOffset, maskBuf.byteLength / 8);

    const feeds = {
      "patches": new ort.Tensor("float32", patches, [1, 512, 768]),
      "pos_embed": new ort.Tensor("float32", pos, [1, 512, 768]),
      "mask": new ort.Tensor("int64", mask, [1, 512])
    };

    console.log("Running inference...");
    const results = await session.run(feeds);
    console.log("Score:", results.score.data[0]);

  } catch (e) {
    console.error(e);
  }
})();
