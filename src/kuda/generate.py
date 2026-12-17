"""Minimal reproducible local Qwen inference example. No model downloads."""
import argparse
from pathlib import Path
from tokenizers import Tokenizer
import torch
from .model import Decoder


def encode(tokenizer,text,*,chat=True):
    if chat:
        text=f"<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"
    return tokenizer.encode(text,add_special_tokens=False).ids


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",type=Path,help="Local Qwen GGUF or HF safetensors folder")
    parser.add_argument("--tokenizer",type=Path,help="Matching tokenizer.json or folder (required for GGUF)")
    parser.add_argument("--bits",type=int,choices=[4,6,8],help="Quantize safetensors when loading")
    parser.add_argument("--prompt",default="What is the capital of France? Reply with one word.")
    parser.add_argument("--max-new-tokens",type=int,default=32)
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--no-graph",action="store_true")
    parser.add_argument("--unfused",action="store_true")
    parser.add_argument("--raw",action="store_true",help="Use a plain prompt without Qwen's chat template")
    args=parser.parse_args()
    path=args.tokenizer or args.model
    if path.is_dir():
        path=path/"tokenizer.json"
    if path.suffix!=".json" or not path.is_file():
        parser.error("Pass --tokenizer pointing to a local tokenizer.json or directory")
    tok=Tokenizer.from_file(str(path))
    ids=encode(tok,args.prompt,chat=not args.raw)
    stop=[t for name in ("<|im_end|>","<|endoftext|>","<|eos|>","<|eot_id|>") if (t:=tok.token_to_id(name)) is not None]
    with torch.cuda.device(args.device),torch.inference_mode():
        model=Decoder.load(args.model,device=args.device,bits=args.bits)
        ctx=model.session(capacity=len(ids)+args.max_new_tokens,graph=not args.no_graph,fused=not args.unfused)
        out=ctx.generate(torch.tensor([ids],device=args.device),args.max_new_tokens,stop=stop)
        print(tok.decode(out[0].tolist(),skip_special_tokens=True))


if __name__=="__main__":
    main()

