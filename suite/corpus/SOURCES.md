# Where the benchmark text comes from

`gen/mix.py` builds `data/prose.txt.gz` and `../passages/passages.txt` from these texts. The texts themselves are not in this repository.

## Novels

All four are in the public domain in the United States: published before 1931. The authors died in 1936 or earlier.

| Book | Author | Project Gutenberg number |
|---|---|---|
| *Katharine Frensham* | Beatrice Harraden (1864-1936) | 42812 |
| *An Ambitious Woman* | Edgar Fawcett (1847-1904) | 38075 |
| *A Lame Dog's Diary* | S. Macnaughtan (1864-1916) | 34777 |
| *Masterman and Son* | W. J. Dawson (1854-1928) | 35608 |

The Project Gutenberg header, licence and notes are removed. This project is not connected to Project Gutenberg.

## Reports

Reports of the Congressional Research Service, a US government agency, from everycrsreport.com. Works of the US government have no copyright in the United
States. Tables, figures, footnotes and headings are removed. The service has not endorsed this project.

| Report | Year | Title |
|---|---|---|
| R43327 | 2019 | Financing Airport Improvements |
| R44028 | 2018 | The Railroad Rehabilitation and Improvement Financing (RRIF) Program |
| R44080 | 2017 | Municipal Broadband: Background and Policy Debate |
| R44544 | 2016 | U.S. Semiconductor Manufacturing: Industry Trends, Global Competition, Federal Policy |
| R44808 | 2018 | Federal Disaster Assistance: The National Flood Insurance Program and Other Federal Disaster Assistance Programs |
| R45039 | 2018 | Defining Broadband: Minimum Threshold Speeds and Broadband Policy |
| R45810 | 2019 | Critical Minerals and U.S. Public Policy |
| R46108 | 2019 | Demand for Broadband in Rural Areas: Implications for Universal Access |
| R46312 | 2020 | Forest Carbon Primer |
| R47121 | 2025 | The ShakeAlert Earthquake Early Warning System and the Federal Role |
| R48089 | 2026 | Columbia River System Operations and the Future of the Lower Snake River Dams |
| R48538 | 2025 | Advanced Lithium-Ion Energy Storage Battery Manufacturing in the United States |
| R48565 | 2025 | Wastewater Infrastructure Funding: Background and Affordability Issues |
| R48759 | 2026 | Surface Transportation Reauthorization: Commercial Trucking Issues |

## Why these

- **Little known.** A model that knows a text by heart guesses the next words far too well, and so does its drafter. Measured with Qwen2.5-3B Q4 (perplexity over 2,048
  tokens; higher means harder to guess): the opening of *Pride and Prejudice* 5.9, these novels 11.9 to 15.6.
- **Old and modern.** Novels alone would be a hundred years old, so about two fifths is English of 2016 to 2026.
- **Decode passages.** Eight from the novels and eight from the reports. They were not chosen by how a model continues them: the test measures speed, whatever the text turns out to be.
- Paragraphs with racial or ethnic slurs are left out.
- The passages, and the text after them, are not in the corpus.
