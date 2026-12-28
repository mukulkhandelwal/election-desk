import {Wllama} from './index.min.js';
const url='https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/50968a4468ef4233ed78cd7c3de230dd1d61a56b/Qwen3-0.6B-Q4_K_M.gguf';
let model;
export async function init(status,signal){
 if(model)return model;
 const m=new Wllama({default:new URL('./wllama.wasm',import.meta.url).href});
 await m.loadModelFromUrl(url,{n_ctx:2048,n_gpu_layers:0,abortSignal:signal,n_threads:1,n_batch:128,progressCallback:({loaded,total})=>status(Math.floor(loaded*100/total)+'%')});
 return model=m
}
export async function ask(prompt,signal){
 const out=await model.createChatCompletion({messages:[{role:'user',content:prompt+' /no_think'}],chat_template_kwargs:{enable_thinking:false},abortSignal:signal,temperature:0,max_tokens:130,repeat_penalty:1.12,stream:false});
 return out.choices[0].message.content
}
