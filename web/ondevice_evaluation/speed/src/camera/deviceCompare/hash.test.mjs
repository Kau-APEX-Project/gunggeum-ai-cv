import {test} from 'node:test';
import assert from 'node:assert/strict';
import {createHash,randomBytes,webcrypto} from 'node:crypto';
import {readFileSync} from 'node:fs';
import {hashModel,sha256JS} from './hash.mjs';
test('SHA-256 fallback matches reference across padding boundaries and model-sized buffers',async()=>{
 for(const n of [0,1,3,55,56,63,64,65,127,128,1000,4403288,8219422]){
  const data=randomBytes(n),buffer=data.buffer.slice(data.byteOffset,data.byteOffset+data.byteLength);
  const expected=createHash('sha256').update(data).digest('hex');
  assert.equal(sha256JS(buffer),expected);assert.equal((await hashModel(buffer,{})).digest,expected);
 }
 assert.equal((await hashModel(new TextEncoder().encode('abc').buffer,webcrypto)).method,'webcrypto');
});
