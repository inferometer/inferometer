# qbench data provenance and licenses

The files `gsm8k.json`, `mmlu_pro.json`, `aime.json`, `humaneval.json`, `cruxeval.json`,
`hellaswag.json`, `winogrande.json` and `truthfulqa.json` in this directory are unmodified JSON row
extracts from the Hugging Face datasets-server, mirroring qbench's `bench_data` snapshot
(2026-12-16). The `custom` task prompts/graders are part of Inferometer (MIT).

**These third-party datasets are NOT MIT-licensed by Inferometer.** Each retains its upstream
license and attribution; see the table below. The repository's root `THIRD_PARTY_NOTICES.md`
carries the same notice and the MIT/Apache-2.0 license texts.

| File | Bench | Upstream dataset | Source | License |
|---|---|---|---|---|
| `gsm8k.json` | GSM8K (300-item subset) | openai/gsm8k (Cobbe et al., 2021) | https://huggingface.co/datasets/openai/gsm8k · https://github.com/openai/grade-school-math | MIT |
| `mmlu_pro.json` | MMLU-Pro (400-item subset) | TIGER-Lab/MMLU-Pro (Wang et al., 2024) | https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro | MIT |
| `aime.json` | AIME validation (30 of 90 selected) | project-numina/aimo-validation-aime | https://huggingface.co/datasets/project-numina/aimo-validation-aime | Apache-2.0 |
| `humaneval.json` | OpenAI HumanEval (164 items) | openai/openai_humaneval (Chen et al., 2021) | https://huggingface.co/datasets/openai/openai_humaneval · https://github.com/openai/human-eval | MIT |
| `cruxeval.json` | CRUXEval output prediction (100 items) | cruxeval-org/cruxeval (Gu et al., 2024) | https://huggingface.co/datasets/cruxeval-org/cruxeval | MIT |
| `hellaswag.json` | HellaSwag validation (200-item subset) | Rowan/hellaswag (Zellers et al., 2019) | https://huggingface.co/datasets/Rowan/hellaswag | MIT |
| `winogrande.json` | WinoGrande validation (200-item subset) | allenai/winogrande (Sakaguchi et al., 2020) | https://huggingface.co/datasets/allenai/winogrande | Apache-2.0 |
| `truthfulqa.json` | TruthfulQA MC1 (100-item subset) | truthfulqa/truthful_qa (Lin et al., 2021) | https://huggingface.co/datasets/truthfulqa/truthful_qa | Apache-2.0 |

## Excluded datasets

- **ARC-Challenge** (`allenai/ai2_arc`, CC BY-SA 4.0) is **not** copied into this repository or
  embedded in the client. Local qbench may still use it; Inferometer does not.
- The LLM-judged (`llmjudge`) and graded visual (`visual`) benches are not included because they
  require an external judge model/provider.

## License notices

### MIT-licensed datasets

GSM8K, MMLU-Pro, HumanEval, CRUXEval and HellaSwag are distributed under the MIT License; the
copyright remains with their respective authors/contributors (see the source repositories above).

```
MIT License

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### Apache-2.0 datasets

AIME (`aimo-validation-aime`), WinoGrande and TruthfulQA are distributed under the Apache
License, Version 2.0 (copyright their respective authors/contributors). A copy of the Apache
License 2.0 text is included in the root `THIRD_PARTY_NOTICES.md`; the canonical license text is
at https://www.apache.org/licenses/LICENSE-2.0.

### Inferometer custom tasks

The `custom` prompts and checks under `suite/qbench/grade.go` are original to the Inferometer
qbench prompt set and are MIT-licensed like the rest of Inferometer (see `LICENSE`).
