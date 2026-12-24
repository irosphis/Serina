# Project Serina licensing

[MITNC-1.0](LICENSE) covers original contributions by irosphis to Project Serina, including original implementations, portions of patches, deployment scripts, tests, and documentation. The license uses [The Shop’s MIT + NO CLAUDE text](https://github.com/the-shop/mitnc/blob/5230ebdd3ca877695d18482a0c079fd1074df595/LICENSE) with the identifier `LicenseRef-MITNC-1.0`.

Section 2 excludes Anthropic and the other parties it defines. Eligible users may use the work commercially, modify it, and distribute it. When redistributing the work, retain the copyright notice, permission notice, and Section 2, and follow the license’s flow-down conditions. The project is source-available because the license restricts who may use it.

## Upstream and third-party materials

A file may contain upstream work alongside Serina changes. Existing licenses continue to govern those upstream portions. MITNC-1.0 does not restrict rights granted directly by the original authors. Retain the relevant notices and license texts when distributing copies that include third-party materials.

| Source | Scope and terms |
| --- | --- |
| [Aila](https://github.com/Blackwood416/Aila/blob/1050aca95b26a2d8b2c144a972e7fb75e9710198/LICENSE) and [Aurex](https://github.com/Blackwood416/Aurex/blob/d04b20324dc886a540a3b6543ec4f28658764ea1/LICENSE) | Original and adapted code by Blackwood416, including the upstream QSA implementation in the patch, retains the [full MIT notice](docs/third-party/Blackwood416-MIT). |
| [Strata](https://github.com/Niko1221/Strata/blob/v0.2.41/LICENSE) | See the [MIT notice for Niko1221 and the Strata contributors](docs/third-party/Strata-LICENSE.txt). Tool-call recovery draws on the cases in [6a134bc](https://github.com/Niko1221/Strata/commit/6a134bcc2f8c13b3f65e763760048d2979803d02) and [18c528b](https://github.com/Niko1221/Strata/commit/18c528b4f22ba23bf030bdb1d7986595e127cf52). |
| ggml | [MIT](third_party/ggml/LICENSE) covers the included quantization tables and associated upstream materials. |
| libsoxr | [GNU LGPL 2.1](third_party/soxr/COPYING.LGPL). See the individual source files for notices. |
| stb_image and dr_libs | See the [stb license](third_party/stb/LICENSE) and the license text in each [dr_libs header](third_party/dr_libs). |
| [simdjson 4.5.0](https://github.com/simdjson/simdjson/tree/v4.5.0) | Available under [MIT](third_party/simdjson/LICENSE-MIT) or [Apache 2.0](third_party/simdjson/LICENSE-APACHE). Bundled components retain their own terms, including [Boost 1.0](third_party/simdjson/LICENSE-BOOST) and the notices in the source files. |

The repository does not distribute model weights or the Intel toolchain. Models, datasets, dependencies downloaded during the build, and toolchains have their own terms. Download scripts and checksum manifests grant no redistribution rights over those files.
