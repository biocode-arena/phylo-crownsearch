# CrownSearch

Infers maximum-likelihood trees from DNA or protein alignments with GTR+G4 or LG+G4, a BIONJ start tree, and NNI plus radius-limited SPR search.

| Fact | Value |
| --- | --- |
| Category | phylo |
| Built by | Gemini 4 Argon (high) |
| Source | C++; 3048 lines of code |

Rank 14 of 24 in the phylo Software Ranking, feed of 2026-11-11.

| Score | This tool | SOTA baseline |
| --- | --- | --- |
| Combined | 71.4 | 82.4 |
| Quality | 81.8 | 94.3 |
| Speed | 40.2 | 36.5 |

## How it works

![CrownSearch, phylo, 13 stages: Encode and compress sites; Set the DNA model; Set the protein model; Estimate pair distances; Join nearest neighbours; Score and refine the tree; Fit rates and refine again; Try a second starting tree; Improve neighbouring splits; Score nearby regrafts; Apply improving regrafts; Refit the model once; Polish lengths and write tree](docs/flow.svg)

*Figure 1. How CrownSearch works. Steps of the default run in the benchmark, summarised by an LLM from the benchmarked source, each anchored to code lines. Tags name the ontology slot.*

It classifies the alignment as nucleotide when at least 85 percent of non-gap characters are A, C, G, T, U or N and under 2 percent are protein-only letters, merges identical columns into weighted patterns, and uses GTR+G4 (initial exchangeabilities 1.0, 2.5, 1.0, 1.0, 2.5, 1.0, empirical base frequencies) or LG+G4, with 4 gamma categories and initial alpha 0.8.
The start tree is a variance-weighted BIONJ tree built from pairwise ML distances read from a 64-point log-spaced lookup table (t from 1e-5 to 6.0), with 32 candidate partners per row and a candidate cache when N exceeds 600.
Likelihoods use conditional vectors with a movable virtual root, gap short-circuiting and Newton-Raphson branch optimization.
Search runs NNI sweeps in which each of the two alternative quartet topologies gets a joint branch re-optimization only if its likelihood lies within 3.5 log-likelihood units of the current value, and a swap is accepted for a gain above 1e-4, then SPR sweeps; alpha, GTR rates (two rounds) or LG versus empirical frequencies are refitted on the tree.
The number of rounds and the SPR radius depend on N: for N up to 200 there are 10 rounds with radius 8; up to 2000 there are 6 rounds with radius 6 or 4; above 2000 there are 4 rounds with radius 4, or 3 when patterns times states exceeds 25000.
For N above 2500 the second BIONJ start under the fitted model is skipped, for N above 3000 SPR runs only in rounds 0 and 1 (radius 3 in round 1), and the time budget is 28000 s instead of 4500 s, checked only between sweeps; a tree is written to the output file after every stage.

## Design compared with established tools

![CrownSearch ranks 14 of 24 in phylo (Combined 71.4, SOTA baseline 82.4). It uses 11 ontology methods; 0 are outside the reference library.](docs/ontology.svg)

*Figure 2. CrownSearch beside the established phylo tools. Top: rank and the three scores (0–100); a dark tick on each bar marks the SOTA baseline (Leading SOTA tools). Below: the ontology methods each tool uses, mapped by an LLM onto a draft ontology, and S, their method-level similarity to CrownSearch. Shared methods show design resemblance, not copying, quality or novelty; a method outside the reference library can still be published or textbook.*

The evidence for each mapped component is in [docs/design_card.md](docs/design_card.md).

## Build and run

`tool/build.sh` builds the tool. `tool/run.sh` runs the tool. The tool follows the biocode-arena contract for phylo.

### Run it on your own data

You need a multiple sequence alignment of DNA sequences or of protein sequences as a FASTA file.
Work in the directory that holds it, and clone this repository into it.
The steps below prepare the input file that the biocode-arena benchmark gave the tool, and run the tool with the command of the benchmark.

The benchmark built and ran the tool on x86-64 Linux with gcc and g++, cmake, make, ninja, Rust, and Python 3.12 with numpy and scipy.
The tool needs no other compiler or library.
If the description above says that the tool runs on a GPU, it also needs an NVIDIA GPU and the CUDA 12.9 toolkit.

The tool reads one file:

| File | Content |
| --- | --- |
| `msa.fasta` | The alignment as FASTA text, not compressed. All sequences have the same length, and `-` marks a gap. Each header line holds only the sequence name, and each name occurs once. |

The command is the same for DNA and for protein: the tool tells the two apart itself.
The benchmark alignments were simulated: 500 to 10,000 sequences, a few hundred to about 41,000 columns, and no letters other than the four bases or the twenty amino acids.
Alignments of real sequences, ambiguity codes such as `N` or `X`, and other sizes are untested.
If the headers of your alignment carry a description after the name, remove it:

```bash
sed '/^>/ s/[[:space:]].*//' alignment.fasta > msa.fasta
```

Build the tool once:

```bash
(cd phylo-crownsearch/tool && bash build.sh)
```

Run the tool with three arguments: the alignment, the output file and the number of threads.

```bash
bash phylo-crownsearch/tool/run.sh msa.fasta tree.nwk 8
```

`tree.nwk` holds one tree in Newick format, with branch lengths and the sequence names of the alignment.
The tree is unrooted and fully resolved.

## Provenance

The `tool/` directory is the benchmarked source, unmodified. Its tree hash equals the artifact hash of the published run records.

Artifact SHA-256 of the source tree: `2f620dc152bb4a802c56b308bfa6069397d6406b7cb18d095e54059d32fe5ecf`.
Catalog key: `phylo/agent/gemini-4-argon-high/2f620dc152bb4a802c56b308bfa6069397d6406b7cb18d095e54059d32fe5ecf`.

Code overlap with established packages: 2.5%.


## License

See [LICENSE](LICENSE).
