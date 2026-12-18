// clef build tests/wasm/Counter.fidproj && node tests/wasm/verify.mjs
import assert from "node:assert/strict"
import {readFileSync} from "node:fs"

const file = process.argv[2] ?? new URL("./build/Counter.wasm", import.meta.url)
const bytes = readFileSync(file)
assert.deepEqual([...bytes.subarray(0,8)], [0,97,115,109,1,0,0,0])
const mod = new WebAssembly.Module(bytes)
const names = ["malloc", "__phg_c_argv_at", "__clef_atomic_store_release_at_i64",
               "__clef_atomic_xchg_acqrel_at_i64", "observe"]
assert.deepEqual(WebAssembly.Module.imports(mod).map(i => [i.module,i.name,i.kind]).sort(),
                 names.map(name => ["env",name,"function"]).sort())
assert.deepEqual(WebAssembly.Module.exports(mod).map(i => i.name).sort(),
                 ["__data_end","__global_base","__heap_base","main","memory"])
function run(factor) {
  let next
  const seen = []
  const unexpected = () => assert.fail("unexpected runtime operation")
  const env = {
    __phg_c_argv_at: unexpected, __clef_atomic_xchg_acqrel_at_i64: unexpected,
    __clef_atomic_store_release_at_i64: unexpected,
    malloc(n) {
      const p = next
      next += Math.max(16, Math.ceil(n/16)*16)
      if (next > memory.buffer.byteLength) memory.grow(1)
      return p
    }
  }
  assert.throws(() => new WebAssembly.Instance(mod, {env}),
    e => e instanceof WebAssembly.LinkError && e.message.includes("observe"))
  env.observe = value => { seen.push(value); return value*factor }
  const {memory, main, __global_base, __data_end, __heap_base} = new WebAssembly.Instance(mod, {env}).exports
  next = __heap_base.value
  assert.ok(__global_base.value <= __data_end.value && __data_end.value <= next && next <= memory.buffer.byteLength)
  return [main(1,0), seen]
}
assert.deepEqual(run(2), [38,[6,19]])
assert.deepEqual(run(3), [75,[6,25]])
console.log("Wasm module, host boundary, 64-bit arithmetic and both import controls passed")
