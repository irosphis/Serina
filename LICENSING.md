# Project Serina 许可范围

[MITNC-1.0](LICENSE) 仅适用于 irosphis 对 Project Serina 的原创贡献，包括自研实现、补丁中的原创部分、部署脚本、测试和文档。许可证采用 [The Shop 发布的 MIT + NO CLAUDE 文本](https://github.com/the-shop/mitnc/blob/5230ebdd3ca877695d18482a0c079fd1074df595/LICENSE)，标识为 LicenseRef-MITNC-1.0。

第 2 节排除 Anthropic 及条款中定义的其他主体。符合条件的使用者可以商用、修改和分发。再分发时请保留版权声明、授权文本和第 2 节，并遵守其中的传递条件。该许可对使用主体有限制，因此本项目以源码可见的形式发布。

## 上游代码和依赖

同一个文件可能同时包含上游代码和 Serina 的改动。原有部分的许可继续有效。MITNC-1.0 不限制第三方直接从原作者取得的权利。分发含有多方代码的副本时，请同时保留相关许可和版权声明。

| 来源 | 适用范围和许可 |
| --- | --- |
| [Aila](https://github.com/Blackwood416/Aila/blob/1050aca95b26a2d8b2c144a972e7fb75e9710198/LICENSE) 和 [Aurex](https://github.com/Blackwood416/Aurex/blob/d04b20324dc886a540a3b6543ec4f28658764ea1/LICENSE) | Blackwood416 的原有代码和移植部分，包括补丁中的上游 QSA 实现，保留[完整 MIT 声明](docs/third-party/Blackwood416-MIT)。 |
| [Strata](https://github.com/Niko1221/Strata/blob/v0.2.41/LICENSE) | 保留 [Niko1221 和 Strata 贡献者的 MIT 声明](docs/third-party/Strata-LICENSE.txt)。工具调用恢复参考了 [6a134bc](https://github.com/Niko1221/Strata/commit/6a134bcc2f8c13b3f65e763760048d2979803d02) 和 [18c528b](https://github.com/Niko1221/Strata/commit/18c528b4f22ba23bf030bdb1d7986595e127cf52) 的案例。 |
| ggml | [MIT](third_party/ggml/LICENSE)，适用于所含量化表和相关上游材料。 |
| libsoxr | [GNU LGPL 2.1](third_party/soxr/COPYING.LGPL)，详见各源文件声明。 |
| stb_image 和 dr_libs | 分别见 [stb 许可](third_party/stb/LICENSE) 及 [dr_libs 各头文件](third_party/dr_libs) 内的许可说明。 |
| [simdjson 4.5.0](https://github.com/simdjson/simdjson/tree/v4.5.0) | 可选 [MIT](third_party/simdjson/LICENSE-MIT) 或 [Apache 2.0](third_party/simdjson/LICENSE-APACHE)。内嵌组件保留各自声明，包括 [Boost 1.0](third_party/simdjson/LICENSE-BOOST) 和源文件中的第三方版权信息。 |

仓库不分发模型权重或 Intel 工具链。模型、数据、构建时下载的依赖及工具链按各自条款使用。下载脚本和校验清单不授予相关文件的再分发权。
