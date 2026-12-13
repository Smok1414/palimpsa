# Data sources (confirmed by the user on 2026-11-21)

Metadata checked on 2026-11-21 via the Hugging Face API (`gated`, `private`, `cardData.license`, file sizes).
All proposed sets are public, not gated, and need no token or login. Download is direct HTTPS
(`https://huggingface.co/datasets/<repo>/resolve/main/<path>`) into `data/raw/`.

Target mixture ~2B tokens: web 60% (1.2B), code 25% (0.5B), math 15% (0.3B). Validation sets are held out
by document from the downloaded shards (no extra download).

| Domain | Repo / files | License | Gated | Size on disk | Tokens (estimate) |
|---|---|---|---|---|---|
| web | `HuggingFaceFW/fineweb-edu`, `sample/10BT/000_00000.parquet`, `001_00000.parquet` (2 of 14) | ODC-By 1.0 + CommonCrawl ToU | no | 4,305,041,546 B | ~1.5B (0.755B per file from 10B / 28.5 GB) |
| math | `HuggingFaceTB/finemath`, `finemath-4plus/train-00000…00001-of-00064.parquet` (2 of 64) | ODC-By 1.0 + CommonCrawl ToU | no | 574,741,670 B | ~0.30B (0.15B per file from 9.6B / 64) |
| code | `allenai/olmo-mix-1124`, `data/starcoder/v1-decon-100_to_20k-2star-top_token_030/documents/python-0000…0005.json.gz` (≤6 of ≥59) | ODC-By 1.0 (StarCoder: permissive-licensed GitHub code) | no | ≤ 653,153,938 B | ~0.5B, measured after the first file |
| eval (10M) | `nyu-mll/blimp`, 67 parquet files | CC BY 4.0 | no | 3,895,588 B | — |
| eval (10M) | `EleutherAI/lambada_openai`, `en/test/en.parquet` | MIT (dataset card) | no | ~1.8 MB | — |

Total ≤ ~5.54 GB. Free space on C: was 64 GB (94% used).

Rejected:
- `bigcode/the-stack-smol` — gated (`auto`), requires accepting terms.
- `bigcode/starcoderdata`, `bigcode/the-stack-v2*` — gated; v2 content lives in Software Heritage S3 (from memory, not re-checked).
- `HuggingFaceTB/smollm-corpus` python-edu, `HuggingFaceTB/stack-edu` — blob IDs only, content from S3 (from memory).
- Alternatives kept in reserve: `codeparrot/codeparrot-clean` (open, Python, 54 × ~247 MB json.gz, no license metadata, 2021), `codeparrot/github-code-clean` (open, 880 × ~355 MB parquet, 314 GB, mixed languages and licenses including GPL/AGPL).

## Downloaded files (sha256 verified against Git LFS metadata)

Revisions (commit pinned at download time):

- `EleutherAI/lambada_openai` @ `900124bf3b8235c6daf21033af9948b3f07346c4`
- `HuggingFaceFW/fineweb-edu` @ `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`
- `HuggingFaceTB/finemath` @ `e92b25a616738fe95dc186b64dfb19f9c8525594`
- `allenai/olmo-mix-1124` @ `99ee6aaace88779d1ef099d36251b91101c1679b`
- `nyu-mll/blimp` @ `877fba0801ffb7cbd8c39c1ff314a46f053f6036`

Code: 5 files (python-0000..0004); one file = 107.31M tokens with the project tokenizer, so 5 files give ~0.54B.

| Domain | Repo | Path | Size, B | sha256 | Match |
|---|---|---|---|---|---|
| web | `HuggingFaceFW/fineweb-edu` | `sample/10BT/000_00000.parquet` | 2,152,819,114 | `b1ba7b2ce4cb5ea6ef42dca40263eabb85f37700d01693a68e9b30a31d78e871` | yes |
| web | `HuggingFaceFW/fineweb-edu` | `sample/10BT/001_00000.parquet` | 2,152,222,432 | `3fcf2dc69cd52503986276d3d2d26a8c356d0f2ea28a0de4fdbda8cf87755693` | yes |
| math | `HuggingFaceTB/finemath` | `finemath-4plus/train-00000-of-00064.parquet` | 286,267,316 | `5d0b26114b4cf309c82a4ba8f6f45857480b27812e23a46b61b45e8bbed61fe5` | yes |
| math | `HuggingFaceTB/finemath` | `finemath-4plus/train-00001-of-00064.parquet` | 288,474,354 | `4f38efdb251638c1a71be4ed380119bdd9966b1d6f200f6ff637e4768cc3930c` | yes |
| code | `allenai/olmo-mix-1124` | `data/starcoder/v1-decon-100_to_20k-2star-top_token_030/documents/python-0000.json.gz` | 110,110,676 | `b616ebdef1811be4bc763a494b87b6c57892e45a31e154f36d726f6770edb73e` | yes |
| code | `allenai/olmo-mix-1124` | `data/starcoder/v1-decon-100_to_20k-2star-top_token_030/documents/python-0001.json.gz` | 108,511,262 | `5dadc39794b74208964e10e8604801db992742faf60c59c2aaf3219e5562d584` | yes |
| code | `allenai/olmo-mix-1124` | `data/starcoder/v1-decon-100_to_20k-2star-top_token_030/documents/python-0002.json.gz` | 108,813,068 | `703d5526f8483ddbfe2d4f0d1207c01a6d8e36431b81e638308e389322855df1` | yes |
| code | `allenai/olmo-mix-1124` | `data/starcoder/v1-decon-100_to_20k-2star-top_token_030/documents/python-0003.json.gz` | 108,031,921 | `9d3d4afb5cee97518bea3e1e536bca859560cbce098f41b5c464ca8c8a54ed92` | yes |
| code | `allenai/olmo-mix-1124` | `data/starcoder/v1-decon-100_to_20k-2star-top_token_030/documents/python-0004.json.gz` | 109,259,450 | `b49210a33d31e3929e461500bbc796a36902eb9b289041799ca42aa98d2a5989` | yes |
| eval | `EleutherAI/lambada_openai` | `en/test/en.parquet` | 1,157,764 | `99d8a9e54cda761c6340ddd4fa6feda7f846ffb0e716afa52968dea75495eea7` | yes |
| eval | `nyu-mll/blimp` | `adjunct_island/train-00000-of-00001.parquet` | 62,231 | `094b1a6c4d8e88d2a193d25b6a8eaf6dc746158c14eec537802dd2b67f57847b` | yes |
| eval | `nyu-mll/blimp` | `anaphor_gender_agreement/train-00000-of-00001.parquet` | 39,201 | `3c3f1d8d9e6aa071151e6455bf121c097ca4f7d9a0a7349ebfc9ec0e193c3472` | yes |
| eval | `nyu-mll/blimp` | `anaphor_number_agreement/train-00000-of-00001.parquet` | 41,547 | `5dc16d19b9b3694589a11a66c7d0d0ca5707d3762a45d8cf0306133151575784` | yes |
| eval | `nyu-mll/blimp` | `animate_subject_passive/train-00000-of-00001.parquet` | 47,282 | `d4c957edec77c6fb5b8afc3cee3b5b54c759458e0a19bca54ba1c35570c1d84e` | yes |
| eval | `nyu-mll/blimp` | `animate_subject_trans/train-00000-of-00001.parquet` | 49,651 | `ef2f412c3f47a8bddc0a365aba51c7ce0678bc2a0d52874df923e008ea32bf2d` | yes |
| eval | `nyu-mll/blimp` | `causative/train-00000-of-00001.parquet` | 48,963 | `cfec48a03e32498177214dd7add31df1200c2e049c6723678cbd3b66b5da52c4` | yes |
| eval | `nyu-mll/blimp` | `complex_NP_island/train-00000-of-00001.parquet` | 78,211 | `4a01cfd34626f006bcf0ae90ca3f340348b20d1f6c0530450f35b7218e1b8db7` | yes |
| eval | `nyu-mll/blimp` | `coordinate_structure_constraint_complex_left_branch/train-00000-of-00001.parquet` | 67,908 | `b776239fe67070fb13d64671fdeb4a31a81dd0693204abf4447fbe2e582c8f8a` | yes |
| eval | `nyu-mll/blimp` | `coordinate_structure_constraint_object_extraction/train-00000-of-00001.parquet` | 51,584 | `55d830a519e53f2400d3c436f751295a83a123f46084f247ce802ebec9585816` | yes |
| eval | `nyu-mll/blimp` | `determiner_noun_agreement_1/train-00000-of-00001.parquet` | 49,893 | `eac75d95c9fa5a1e6e560918d8a2edf64e4c6e0fae8622a7389bbd5ec514727f` | yes |
| eval | `nyu-mll/blimp` | `determiner_noun_agreement_2/train-00000-of-00001.parquet` | 49,527 | `17520554fff0a78a122cc5bf92708e64099b6907d1791c029a1c254e20089bca` | yes |
| eval | `nyu-mll/blimp` | `determiner_noun_agreement_irregular_1/train-00000-of-00001.parquet` | 47,274 | `b73d7c301e81f55ce3631cf2c0a02de83a1c5fdf70fdaef4bff90ac5d4f60c7d` | yes |
| eval | `nyu-mll/blimp` | `determiner_noun_agreement_irregular_2/train-00000-of-00001.parquet` | 47,422 | `73c404f947d00d35d8b21cce80d0c23b51268873fa834d162018fb45927d1c6c` | yes |
| eval | `nyu-mll/blimp` | `determiner_noun_agreement_with_adj_2/train-00000-of-00001.parquet` | 56,346 | `732f6dc785f282ef4757e119c847feef552c324b7125bb5191eb1f1377ef060d` | yes |
| eval | `nyu-mll/blimp` | `determiner_noun_agreement_with_adj_irregular_1/train-00000-of-00001.parquet` | 54,405 | `939567391e6ec007ef20a9f8306f41b2ee0e25c380842550ca46bcf0484ceca9` | yes |
| eval | `nyu-mll/blimp` | `determiner_noun_agreement_with_adj_irregular_2/train-00000-of-00001.parquet` | 54,064 | `e71c6a9baf9cf00d9e4bee09ac01590f9f3f96265ea80821ce309696d840811a` | yes |
| eval | `nyu-mll/blimp` | `determiner_noun_agreement_with_adjective_1/train-00000-of-00001.parquet` | 55,682 | `dd61dd23aa32be9bfe5f8c440a1bfc1720bde1543428cbe919a1359f53fa8cfb` | yes |
| eval | `nyu-mll/blimp` | `distractor_agreement_relational_noun/train-00000-of-00001.parquet` | 59,641 | `2e0cef46676c822f3443d91aab2daaab23e177bc9b033d2eb50324df29052ae9` | yes |
| eval | `nyu-mll/blimp` | `distractor_agreement_relative_clause/train-00000-of-00001.parquet` | 77,897 | `c23c03ee033d92d9c22061089a80cbca29da2d337764bfa9bd20dc9d14d42afc` | yes |
| eval | `nyu-mll/blimp` | `drop_argument/train-00000-of-00001.parquet` | 39,961 | `4acf04febbe94ca4d8e0d12d2e02c808fb028c3501f4e66e62b1a1e2bfc8fdf3` | yes |
| eval | `nyu-mll/blimp` | `ellipsis_n_bar_1/train-00000-of-00001.parquet` | 92,776 | `58edad00d53c2abe73e721a8afdd6220c06c5bf3aeb860da8670249b181a5fa1` | yes |
| eval | `nyu-mll/blimp` | `ellipsis_n_bar_2/train-00000-of-00001.parquet` | 98,882 | `7506bd80abb5c2d54afddf64042bc2df6d587b271f37832c2dcdfa1b66c11d70` | yes |
| eval | `nyu-mll/blimp` | `existential_there_object_raising/train-00000-of-00001.parquet` | 76,641 | `1c63d5b77b5d40e0a8d475342d9893f2809093653b08c04f69f8a17252a98809` | yes |
| eval | `nyu-mll/blimp` | `existential_there_quantifiers_1/train-00000-of-00001.parquet` | 51,576 | `ac2e197d55304a262bfeddaa498163f475e6da53dcab819892c799f58a229d99` | yes |
| eval | `nyu-mll/blimp` | `existential_there_quantifiers_2/train-00000-of-00001.parquet` | 52,092 | `df307122fda88d067682497963044cfff29e3de5d9a88ace338e61d91e016f55` | yes |
| eval | `nyu-mll/blimp` | `existential_there_subject_raising/train-00000-of-00001.parquet` | 59,519 | `1e281bf8a80a598b73f173f575003f6c3a7899143dd27412e18c06e5b561e171` | yes |
| eval | `nyu-mll/blimp` | `expletive_it_object_raising/train-00000-of-00001.parquet` | 88,607 | `45a0a957726a018283bb5eaefc7a902257b363234f9b8793a73f8c4acfd20347` | yes |
| eval | `nyu-mll/blimp` | `inchoative/train-00000-of-00001.parquet` | 39,842 | `cb452cd6ee3795f19a6b6e8b4328172610610c8cd9ed943c58c1ebbcd7e769cd` | yes |
| eval | `nyu-mll/blimp` | `intransitive/train-00000-of-00001.parquet` | 42,387 | `f04f66e0a30a5f0ca8bbe130ed8f680ccf09d42a1e7971a1520352d37b667627` | yes |
| eval | `nyu-mll/blimp` | `irregular_past_participle_adjectives/train-00000-of-00001.parquet` | 36,654 | `77d65967bbf67977e0ccaa13f190a3ebcf2066222fa6bb343841257d6ad564c3` | yes |
| eval | `nyu-mll/blimp` | `irregular_past_participle_verbs/train-00000-of-00001.parquet` | 37,297 | `f6acd480c04c37beac4a65252edf51b2472c391646ec55ff04794d29b0f1338e` | yes |
| eval | `nyu-mll/blimp` | `irregular_plural_subject_verb_agreement_1/train-00000-of-00001.parquet` | 50,725 | `b4b07609019d870a0b95ee8245d0e3d97ea9999098d58eb03b49dbfe1a975e2c` | yes |
| eval | `nyu-mll/blimp` | `irregular_plural_subject_verb_agreement_2/train-00000-of-00001.parquet` | 42,707 | `66a1bf6bba6daad40a9d90676e5f7971bf2f12543f96557968fa60ab40e25adc` | yes |
| eval | `nyu-mll/blimp` | `left_branch_island_echo_question/train-00000-of-00001.parquet` | 50,481 | `41a535903bc7f138d556dc01cff7cb6d9d8cc8e5d40fca1cb17e5da18ce12ae4` | yes |
| eval | `nyu-mll/blimp` | `left_branch_island_simple_question/train-00000-of-00001.parquet` | 50,293 | `8c718b6f37cb5674c5f8dfd2094d7cd54c43fe6f86154cf3a73eaf2dc74aa721` | yes |
| eval | `nyu-mll/blimp` | `matrix_question_npi_licensor_present/train-00000-of-00001.parquet` | 51,899 | `a7ed0834104a8fe81b389072c856c10779d660295f924067362740d7901d3532` | yes |
| eval | `nyu-mll/blimp` | `npi_present_1/train-00000-of-00001.parquet` | 51,981 | `cca3e48e8a08528c06eaec33e9a53aa2875048642f6b38f8c03355c008a55c4f` | yes |
| eval | `nyu-mll/blimp` | `npi_present_2/train-00000-of-00001.parquet` | 51,661 | `44cdf2e5c7964d7618370927e5a86753f87de84b4b53555ed19f710eb61f8240` | yes |
| eval | `nyu-mll/blimp` | `only_npi_licensor_present/train-00000-of-00001.parquet` | 51,361 | `8e26a57bc8d8625bfcc1cc018d6c46944abf202aa5f874a39a0f04c24df9e178` | yes |
| eval | `nyu-mll/blimp` | `only_npi_scope/train-00000-of-00001.parquet` | 84,970 | `c5c14f42c274448aaaaa7fe0e94440f9fdbe5c01a9cf1673af824189678d90e7` | yes |
| eval | `nyu-mll/blimp` | `passive_1/train-00000-of-00001.parquet` | 53,931 | `3bcb3d7397215b8fc4804d74c6c2accf37c649cdf3976a56d8964004ed4f0ee5` | yes |
| eval | `nyu-mll/blimp` | `passive_2/train-00000-of-00001.parquet` | 40,499 | `ee29e69ca55ec89cf648a57595f13c2b7271995ffb3329e10233a6703dbdd1bf` | yes |
| eval | `nyu-mll/blimp` | `principle_A_c_command/train-00000-of-00001.parquet` | 67,867 | `6d18116ede2c686232348552e632f04be358cc62ce1a8c3d65e32263c625c887` | yes |
| eval | `nyu-mll/blimp` | `principle_A_case_1/train-00000-of-00001.parquet` | 61,092 | `6615f7f1572b9bcc335be59e7645002ceb2c95d92dc2371551c91db48d9a9a55` | yes |
| eval | `nyu-mll/blimp` | `principle_A_case_2/train-00000-of-00001.parquet` | 56,430 | `e3a13d2ab24f231adbc9b3dda2fcd448883855199419db178a449c42eee1d097` | yes |
| eval | `nyu-mll/blimp` | `principle_A_domain_1/train-00000-of-00001.parquet` | 59,120 | `5efcec2af824973d3eca500ee3591d444b5cc56569394c7bb1e0fb8a95efcd35` | yes |
| eval | `nyu-mll/blimp` | `principle_A_domain_2/train-00000-of-00001.parquet` | 58,464 | `5de4982ab8ba2914d476335ba48956cc5c26e24c5ae0b64b8aed7ab06cf2903b` | yes |
| eval | `nyu-mll/blimp` | `principle_A_domain_3/train-00000-of-00001.parquet` | 52,859 | `25227d39f6168b88f5b3ee0b35d0f6dd8105545016d76764d11c27f6031844d5` | yes |
| eval | `nyu-mll/blimp` | `principle_A_reconstruction/train-00000-of-00001.parquet` | 44,480 | `bd57fef2d8e907730bfdf9be1048bfaa75571b8a5c3481219b08254df544feb1` | yes |
| eval | `nyu-mll/blimp` | `regular_plural_subject_verb_agreement_1/train-00000-of-00001.parquet` | 49,466 | `602d82e663e7d8d73aad82eeb8b4f6d1f578dcf33121a54fd639e3f0d5196aeb` | yes |
| eval | `nyu-mll/blimp` | `regular_plural_subject_verb_agreement_2/train-00000-of-00001.parquet` | 43,365 | `47b11c839024e89b06eae89dc874c1f5c447b384dfadec7ed0f812e97e4ba5a3` | yes |
| eval | `nyu-mll/blimp` | `sentential_negation_npi_licensor_present/train-00000-of-00001.parquet` | 54,830 | `2f2e30c846249f580be81a8a1276db371351bae9bf7c569e59679169404608dc` | yes |
| eval | `nyu-mll/blimp` | `sentential_negation_npi_scope/train-00000-of-00001.parquet` | 90,157 | `06afb479723e7bff4071ca2f1511c1a78b8849331d09c608aa963fee057f8ac2` | yes |
| eval | `nyu-mll/blimp` | `sentential_subject_island/train-00000-of-00001.parquet` | 56,666 | `a096e1ea8ff2e05ae00f0a52663f46598acc535ef108a7d3b2bbd73607b082f1` | yes |
| eval | `nyu-mll/blimp` | `superlative_quantifiers_1/train-00000-of-00001.parquet` | 48,453 | `eba2e172058aaa24858464ab6e79455564e2e220d18863395897895ce8fcec4e` | yes |
| eval | `nyu-mll/blimp` | `superlative_quantifiers_2/train-00000-of-00001.parquet` | 50,480 | `76eadb284f7c21aefe83c8eff7cf43afb446d237efbfbcb74962311650e5ba5e` | yes |
| eval | `nyu-mll/blimp` | `tough_vs_raising_1/train-00000-of-00001.parquet` | 44,779 | `defbb5c0cb9b3d4b4b5f1571e64df8ba37428619bb4943d4d228ad5caf83f4d7` | yes |
| eval | `nyu-mll/blimp` | `tough_vs_raising_2/train-00000-of-00001.parquet` | 61,465 | `01d9c6a6b0df268db59ce28ef6904541df2c0755cb5915b2f1f5dbcf08c3d82a` | yes |
| eval | `nyu-mll/blimp` | `transitive/train-00000-of-00001.parquet` | 55,090 | `1c92b23164784bdb7b721a87969a883ce76fcb13b7b2e2240230f67800544432` | yes |
| eval | `nyu-mll/blimp` | `wh_island/train-00000-of-00001.parquet` | 52,808 | `63e455edde12fd76bca6e9287cb80920833b705ac656bc5ad105831b3327f219` | yes |
| eval | `nyu-mll/blimp` | `wh_questions_object_gap/train-00000-of-00001.parquet` | 70,049 | `5107d0b8a4057d6f778a01253de18ee1de6c125b42ee6dc75111aeee43e20b41` | yes |
| eval | `nyu-mll/blimp` | `wh_questions_subject_gap/train-00000-of-00001.parquet` | 71,632 | `a58be1f30174106b6934ca13a7d89716e380a8f2ccd051f6bc20e85ba19904a4` | yes |
| eval | `nyu-mll/blimp` | `wh_questions_subject_gap_long_distance/train-00000-of-00001.parquet` | 98,913 | `ca30473b9569b256cc7707d02668db436d097c810466c8cb60b1b7315ddb10e9` | yes |
| eval | `nyu-mll/blimp` | `wh_vs_that_no_gap/train-00000-of-00001.parquet` | 71,710 | `92fc7e67b32b10f6e94b6b4c094204c51bb1b622d48812d714e33f91b6603fe2` | yes |
| eval | `nyu-mll/blimp` | `wh_vs_that_no_gap_long_distance/train-00000-of-00001.parquet` | 95,504 | `e1aa6fd1c7406b3bea5206e954b75f1dec7dd17c1019d526abe6005e715b38b3` | yes |
| eval | `nyu-mll/blimp` | `wh_vs_that_with_gap/train-00000-of-00001.parquet` | 60,291 | `c905f68e44327d8a970a0341a4a023f4f70e402f382c0262f702cd5946b58c68` | yes |
| eval | `nyu-mll/blimp` | `wh_vs_that_with_gap_long_distance/train-00000-of-00001.parquet` | 84,147 | `c2adf0cb1714de75ac960e59eeed74c0fada5babee2e0cd6c2721b90aa8ed829` | yes |

Total: 77 files, 5,429,562,945 bytes, all matched: True.

## Prepared token data (2026-11-21, v2: literal special tokens escaped)

Tokenizer: byte-level BPE, 32,000 tokens (EOS=0, PAD=1), digits split, trained on 300 MB (60/25/15), `data/tokenizer/tokenizer.json`. Documents are encoded with `encode_special_tokens=True`, so literal `<|endoftext|>` / `<|pad|>` strings in text are ordinary tokens (v1 had 1 such case in web and 40 in code). Checked: EOS count = document count in every train file, EOS only at document ends in val, PAD count 0.

Bytes/token (held-out 5 MB / deduplicated val): web 4.414 / 4.366, code 3.377 / 3.427, math 3.018 / 3.231.

| Domain | Train tokens | Train docs | Val tokens (dedup) | Val docs | Dropped exact | Dropped 13-gram >=50% |
|---|---|---|---|---|---|---|
| web | 1,585,818,532 | 1,452,946 | 2,185,289 | 1,991 | 18 | 45 |
| code | 527,949,558 | 332,386 | 2,444,229 | 1,494 | 0 | 60 |
| math | 333,731,463 | 207,887 | 2,058,640 | 1,366 | 0 | 107 |

Exact duplicates inside train (normalised-text hash): web 7,781 docs (0.54% docs, 0.52% tokens), code 2 docs (0.00% docs, 0.00% tokens), math 0 docs (0.00% docs, 0.00% tokens), all_domains 7,783 docs (0.39% docs, 0.33% tokens).

## Token files staged for the private Kaggle dataset

Dataset id: `smsmoke312tgewdw/palimpsa-tokens-v1` (private). Folder: `data/kaggle_upload/` (hard links).

| File | Size, B | sha256 |
|---|---|---|
| `web_train.bin` | 3,171,637,064 | `55b2466c0ab14c674fb13830acafddbb681e7cc016ed52be8fff9682cfef3d13` |
| `web_val.bin` | 4,370,578 | `308d318edca79eccf4582307dc64123a5450ffa88c0125905006a1f2705ae70f` |
| `web_val_offsets.npy` | 16,064 | `50be79286663619a81c0c3eb4df358150dfe0b8081d737399370589abfd14df2` |
| `code_train.bin` | 1,055,899,116 | `b0c22964fc2857a407fff544154d65c3afc24b1251596fc0cd0f96d48a2984cc` |
| `code_val.bin` | 4,888,458 | `c4619a3b316d4148ee739462ffa6596b2af427e9c8f610565db825a282069c89` |
| `code_val_offsets.npy` | 12,088 | `4a92d03f47578806b6823d6072209feff7a0b3e41a212addf7c84d1a898d8587` |
| `math_train.bin` | 667,462,926 | `a0264d5bf3005dd1a342bc24366f9791563d3140688488fafab4e434deb106e5` |
| `math_val.bin` | 4,117,280 | `da76573ce25fadc8cb4b7b2b667fc26ff8d5e9ce1573655e9ab617f98b41223f` |
| `math_val_offsets.npy` | 11,064 | `b503be707c8d49a7ab3f5ebe6de3f2d41c4bcbfe1deb44c00fd8c24690331aa3` |
| `tokenizer.json` | 2,254,601 | `cbc1e52e96a180103432fa174ba10965cdf2cdcd0d9862c8adaf0f61f4c5870a` |

Evaluation sets added to the folder (unmodified parquet, flattened because Kaggle drops sub-folders): 67 × `blimp_<task>.parquet` (3,895,588 B, sha256 = the `nyu-mll/blimp` hashes above) and `lambada_openai_en.parquet` (1,157,764 B). `SHA256SUMS.txt` (8,100 B) covers all 78 data files; `sha256sum -c` passed locally. `dataset-metadata.json` (932 B) is CLI metadata and is not uploaded through the web UI. Upload size: 4,915,722,591 B in 78 files + SHA256SUMS.txt.
