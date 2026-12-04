<div align="center">

<img src="docs/assets/hero-banner-ar.svg" alt="FedHetX: فصل الإشارة عن الضوضاء في إسنادات السمات الاتحادية" width="100%" />

<br />

[![English README](docs/assets/btn-english.svg)](README.md)
[![AAAI 2027](https://img.shields.io/badge/AAAI_2027-Main_Technical_Track-6366F1?style=for-the-badge)](#citation)
[![License: MIT](https://img.shields.io/badge/License-MIT-10B981?style=for-the-badge)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](fedhetx/ENVIRONMENT.md)
[![Tests: 16 Passing](https://img.shields.io/badge/Pytest-16_Passing-10B981?style=for-the-badge&logo=pytest&logoColor=white)](#library-usage)
[![Dashboard: Offline](https://img.shields.io/badge/Dashboard-~81_KB_Offline-22D3EE?style=for-the-badge&logo=html5&logoColor=white)](#quick-inspection)

<br />

🌐 **اللغة / Language:** [**English**](README.md) • **العربية**

<br />

**الحزمة التقنية المعتمدة**

![Python 3.11](https://img.shields.io/badge/Python-3.11.9-3776AB?style=flat-square&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-1.26.4_(%3C2)-013243?style=flat-square&logo=numpy&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-1.11.4-8CAAE6?style=flat-square&logo=scipy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4.2-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-2.1.4-150458?style=flat-square&logo=pandas&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-3.8.4-11557C?style=flat-square)
![SHAP](https://img.shields.io/badge/SHAP-0.44.0-FF4B4B?style=flat-square)
![joblib](https://img.shields.io/badge/joblib-1.4.2-4B5563?style=flat-square)

<br />

</div>

<div align="center" dir="rtl">

[🧭 نظرة عامة](#overview) • [🏗️ البروتوكول والبنية](#architecture) • [⚡ الفحص السريع](#quick-inspection) • [⚙️ التثبيت والبيئة](#installation) • [🔬 إعادة الإنتاج](#reproduction) • [📊 النتائج والنطاق](#results) • [📦 مكتبة المُقدِّرات](#library-usage) • [⚠️ القيود والحلول](#limitations) • [🗂️ هيكل المستودع](#repository-layout) • [📝 الاستشهاد والرخصة](#citation)

</div>

<br />

<div dir="rtl">

<details>
<summary><b>📑 فهرس المحتويات الكامل</b></summary>

1. [🧭 نظرة عامة وصياغة المشكلة](#overview)
2. [🏗️ البروتوكول والبنية المعمارية](#architecture)
3. [⚡ الفحص السريع (دون تثبيت)](#quick-inspection)
4. [⚙️ التثبيت وإعداد البيئة](#installation)
5. [🔬 إعادة إنتاج نتائج الورقة البحثية](#reproduction)
6. [📊 النتائج الرئيسة والنطاق المنهجي الصادق](#results)
7. [📦 مكتبة المُقدِّرات المستقلة والاختبارات](#library-usage)
8. [⚠️ القيود المنهجية واستكشاف الأخطاء وحلّها](#limitations)
9. [🗂️ هيكل المستودع](#repository-layout)
10. [📝 الاستشهاد والمساهمة والرخصة](#citation)

</details>

<br />

تضمّ هذه الحزمة الشيفرة البرمجية الرسمية، والمخرجات التجريبية المحسوبة مسبقاً، ولوحة التحكم التفاعلية العاملة دون اتصال بالإنترنت، وملف الملحق العلمي ([`supplementary.pdf`](supplementary.pdf)) للورقة البحثية المقبولة في **المسار التقني الرئيسي لمؤتمر AAAI-27** بعنوان: **«التفسيرات الاتحادية تحليلٌ تلوي: فصل الإشارة الحقيقية عن الضوضاء في تباين تفسيرات العملاء»** *(Adeel Ahmad · Ali Akarma · Mansur Arief)*.

تُستخلص كل قيمة عددية وردت في الورقة البحثية مباشرةً من ملف `JSON` مقابل داخل المجلد [`results/`](results/). وقد ضُبطت بذور العشوائية صراحةً في جميع البرامج النصية؛ لذا فإن إعادة تشغيل التجارب الاصطناعية تُنتج مخرجات `JSON` مطابقة بايتاً ببايت (باستثناء قياس الزمن الفعلي للتشغيل <code dir="ltr">server_ms_per_round</code> في الملف [`results/e8_cost.json`](results/e8_cost.json)).

> [!NOTE]
> تتوافر البراهين الرياضية والتجارب الموسّعة المشار إليها بـ «الملحق» (*supplement*) في الورقة داخل الملف [`supplementary.pdf`](supplementary.pdf). أمّا ملفات مصدر `LaTeX` الخاصة بالورقة فتُدار بشكل منفصل وليست جزءاً من هذا المستودع.

</div>

<img src="docs/assets/divider.svg" alt="" width="100%" />

<div dir="rtl">

<a id="overview"></a>
## 🧭 نظرة عامة وصياغة المشكلة

عندما يحسب العملاء في شبكة تعلّم اتحادي إسنادات السمات المحلية (*Feature Attributions*) لنموذج مشترك، تختلف تفسيراتهم فيما بينها بطبيعة الحال. وتقع مسارات التجميع التقليدية في أحد مأزقين: إمّا أن **تطمس هذا الاختلاف بالمتوسط الحسابي** (فتُعامل التباين بأكمله بوصفه ضوضاء)، أو أن **تُبلغ عن التشتّت الخام عبر العملاء** (فتُعامل التباين بأكمله بوصفه عدم تجانس حقيقياً بين مجتمعات العملاء).

<div align="center">
  <img src="figs/fig_nonident.png" width="760" alt="عدم قابلية تمييز التفسيرات الاتحادية المعتمدة على تقدير نقطي واحد" />
  <br />
  <sub><em><b>القضية 1 (Proposition 1)</b> (<a href="results/e4_nonident.json"><code>results/e4_nonident.json</code></a>). عند الاكتفاء بتقدير نقطي واحد من كل عميل، يرسم التباين الضمني بين العملاء &tau;&#770;&sup2; مساراً خطياً غير قابل للتمييز بتغيّر التباين الداخلي المفترض v<sub>0</sub> (الخط الرمادي). ويعيد التكرار المحلي في FedHetX تقدير التباين الداخلي v&#770; = 0.0350 (الخط الأزرق المتقطع)، ليحدّد بدقة التباين الحقيقي &tau;&sup2; = 0.05 (المعيّن الأخضر).</em></sub>
</div>

<br />

تتحلّل إسنادات السمات المرصودة لدى العميل $k$ للسمة $j$ إلى أربعة مكوّنات متمايزة:

<div dir="ltr">

```math
\hat{\phi}_{k,j} = \theta_j + \eta_{k,j} + \varepsilon_{k,j} + \xi_{k,j}
```

</div>

| الحدّ الرياضي | التوزيع الإحصائي / المعنى | الدور في تفكيك التباين |
|---|---|---|
| **$\theta_j$** | متوسط الإجماع السكاني للسمة $j$ | الأهمية الأساسية للسمة على مستوى الشبكة |
| **$\eta_{k,j}$** | $\eta_{k,j} \sim \mathcal{N}(0, \tau_j^2)$ | **عدم التجانس الحقيقي بين العملاء** (الإشارة المستهدفة) |
| **$\varepsilon_{k,j}$** | $\varepsilon_{k,j} \sim \mathcal{N}(0, v_{k,j})$ | ضوضاء العيّنة المحدودة الناتجة عن صِغَر بيانات العميل $D_k$ |
| **$\xi_{k,j}$** | $\xi_{k,j} \sim \mathcal{N}(0, \sigma_{\text{alg}}^2)$ | تباين مونت كارلو الصادر عن المُفسِّرات العشوائية (مثل `KernelSHAP`) |

### مقارنة القدرات المنهجية مع الطرائق القائمة

| المنهجية | فصل $\tau_j^2$ عن $v_k + \sigma_{\text{alg}}^2$ | الاختبار الصفري المُعايَر | جولات اتصال إضافية | الانحياز / `AUROC` (<code dir="ltr">results/q1.json</code>) |
|---|---|---|---|---|
| **التشتّت الساذج (Naive)** | ![No](https://img.shields.io/badge/Split-No-F43F5E?style=flat-square) غير منحاز لـ $\tau^2 + \bar{v}$ فقط | ![None](https://img.shields.io/badge/Null-None-64748B?style=flat-square) لا يوجد | `0` | <code dir="ltr">+0.152</code> / `0.651` |
| **متوسط SHAP الاتحادي** | ![Partial](https://img.shields.io/badge/Split-Partial-F59E0B?style=flat-square) ترجيح بحجم العيّنة فقط | ![None](https://img.shields.io/badge/Null-None-64748B?style=flat-square) لا يوجد | `0` | <code dir="ltr">+0.046</code> / `0.846` |
| **الانحدار بدلالة الحجم** | ![Partial](https://img.shields.io/badge/Split-Partial-F59E0B?style=flat-square) يغفل تباين المُفسِّر العشوائي | ![None](https://img.shields.io/badge/Null-None-64748B?style=flat-square) لا يوجد | `0` | <code dir="ltr">+0.024</code> / `0.742` |
| **FedHetX (REML + معايرة)** | ![Yes](https://img.shields.io/badge/Split-Yes-10B981?style=flat-square) يُفكّك $\hat{\sigma}_k, \hat{\omega}_k, \hat{\tau}_j^2$ بدقة | ![Bootstrap](https://img.shields.io/badge/Null-20k_Bootstrap-10B981?style=flat-square) 20,000 سحب تمهيدي | `0` | **<code dir="ltr">+0.007</code> / `0.878`** |

</div>

<img src="docs/assets/divider.svg" alt="" width="100%" />

<div dir="rtl">

<a id="architecture"></a>
## 🏗️ البروتوكول والبنية المعمارية

<div align="center">
  <img src="docs/assets/fedhetx-pipeline.gif" alt="مخطط بروتوكول FedHetX وتجزئة التباين" width="100%" />
</div>

<details>
<summary><b>🔎 استعراض مخطط التدفق التفاعلي (Mermaid)</b></summary>

<div dir="ltr">

```mermaid
flowchart LR
    subgraph Client["Client k: Local Replication"]
        C1["R explainer reseeds -> omega_k"]
        C2["B local bootstraps -> sigma_k"]
    end
    subgraph Uplink["Single-Round Uplink"]
        U1["3d + 1 floats: (phi_k, sigma_k, omega_k, n_k)"]
    end
    subgraph Server["Server: Meta-Analysis & Null Calibration"]
        S1["v_k = sigma_k + omega_k / R -> REML tau2 and I2"]
        S2["20k Parametric Bootstrap Q* and BH flags"]
    end
    subgraph Artifacts["Reproducible Outputs"]
        O1["results/*.json"]
        O2["figs/*.pdf and dashboard/index.html"]
    end
    C1 --> U1
    C2 --> U1
    U1 --> S1
    S1 --> S2
    S2 --> O1
    O1 --> O2
```

</div>

</details>

### آلية استعادة التمييز الإحصائي دون جولات اتصال إضافية

1. **التكرار المحلي لدى العميل ([`fedhetx/run_experiments.py`](fedhetx/run_experiments.py)):** على البيانات المحلية الثابتة $D_k$ ذات الحجم $n_k$، يُجري العميل $k$ عدد **$R$ من عمليات إعادة التهيئة العشوائية للمُفسِّر** لتقدير تباين المُفسِّر $\hat{\omega}_k$ ومتوسط الإسناد $\hat{\phi}_k$، إضافةً إلى **$B$ عيّنة تمهيدية (Bootstrap)** من $D_k$ (بإجمالي تباين $\hat{u}_k$) لعزل تباين العيّنة المحدودة عبر $\hat{\sigma}_k = \max(\hat{u}_k - \hat{\omega}_k, 0)$.
2. **الإرسال الصاعد الأحادي بتجزئة التباين (<code dir="ltr">3d + 1</code> قيمة عشرية):** بدلاً من إرسال $d$ إحداثياً فقط، يرفع العميل $k$ الحزمة $(\hat{\phi}_k, \hat{\sigma}_k, \hat{\omega}_k, n_k)$ في **جولة اتصال واحدة دون أي جولات إضافية**—أي **`61` قيمة عشرية** لنموذج يضم `20` سمة (بزيادة `3.05x` مقارنةً بـ `20` قيمة، مقابل `41` قيمة لو أُرسل مجموع التباين وحده). ويُعدّ إرسال التباين مُجزّأً أمراً إلزامياً لأن المعايرة الصفرية تُعيد محاكاة قانونَي توزيع $\chi^2$ المستقلين للمكوّنين $(R, B)$ ([`fedhetx/calibration.py`](fedhetx/calibration.py)).
3. **التحليل التلوي على الخادم والاستدلال المُعايَر ([`fedhetx/estimators.py`](fedhetx/estimators.py)، [`fedhetx/calibration.py`](fedhetx/calibration.py)):** يعيد الخادم تركيب $\hat{v}_k = \hat{\sigma}_k + \hat{\omega}_k / R$، ويحلّ معادلة REML لتقدير $\hat{\tau}_j^2$ وحساب كسر الإشارة:

<div dir="ltr">

```math
I^2_j = \frac{\tau_j^2}{\tau_j^2 + v_{\text{typical}, j}}
```

</div>

- **تكلفة الحوسبة على الخادم ([`results/e8_cost.json`](results/e8_cost.json)):** عند $K = 20$ و$d = 20$، يستغرق تقدير REML مع فترات ثقة $Q$-profile نحو **`98.49` مللي ثانية لكل جولة**، بينما يضيف التمهيد البارامتري الصفري ($2 \times 10^4$ سحب) **`47.03` مللي ثانية لكل سمة**.
- **الزمن الفعلي لدى العميل ([`results/cost_timing.json`](results/cost_timing.json)):** يستغرق التدقيق التسلسلي الكامل لبيانات Adult ($K = 10$ باستخدام `KernelSHAP` في عملية واحدة) متوسط **`114.9` ثانية** عند $(R, B) = (3, 6)$ و**`176.2` ثانية** عند $(R, B) = (5, 10)$.

</div>

<img src="docs/assets/divider.svg" alt="" width="100%" />

<div dir="rtl">

<a id="quick-inspection"></a>
## ⚡ الفحص السريع (دون تثبيت)

يتيح المساران الآتيان التحقّق من جميع النتائج **دون الحاجة إلى تثبيت أي حِزم بايثون أو إنشاء بيئة افتراضية**.

### 1. لوحة التحكم التفاعلية العاملة دون إنترنت

افتح الملف [`dashboard/index.html`](dashboard/index.html) مباشرةً في أي متصفح (بنقر مزدوج أو عبر <code dir="ltr">file://</code>). وهي صفحة `HTML` مفردة ومكتفية ذاتياً بحجم `83,005` بايت (`~81 KB`)، لا تُجري **أي اتصالات شبكية خارجية**، وتدعم التبديل بين الوضعين الفاتح والداكن.

| المحطة | المحتوى التفاعلي | ملفات النتائج المُغذّية |
|---|---|---|
| **00 · الأطروحة الرئيسة** | مؤشرات الأداء الرئيسة وشريط تفكيك التباين | `q1.json`، `oracle_i2_adult.json`، `e8_cost.json` |
| **01 · عدم قابلية التمييز** | منزلق تفاعلي لقيمة $v_0$ لتوضيح القضية 1 | نموذج تحليلي (`e4_nonident.json`) |
| **02 · البروتوكول والتكلفة** | تفصيل حمولة <code dir="ltr">3d + 1</code> وزمن التنفيذ على الخادم | `e8_cost.json` |
| **03 · الاسترجاع الاصطناعي** | جدول قابل للفرز لقيم الانحياز و`RMSE` و`AUROC` والمقارِن البايزي | `q1.json`، `q1_bayes.json` |
| **04 · تغطية الشبكات الصغيرة ($K$)** | معدلات البتر الصفري وتغطية فترات الثقة (`KH` مقابل `Wald`) | `q2.json` |
| **05 · ميزانية التكرار** | منحنى التقارب بدلالة $\min(R, B)$ | `rb.json` |
| **06 · البيانات الحقيقية والنطاق** | مخطط التشتت، ومخطط الغابة، ومُحدِّد النطاق الصادق $3 \times 3$ | `oracle_i2_*.json`، `adult_*.json`، `bank.json`، `heart_natural.json` |
| **07 · التدقيق البصري (`MNIST`)** | شبكة $7 \times 7$ مع أداة فحص بوابة المقدار | `mnist_fedavg_ig.json` |

لإعادة بناء [`dashboard/index.html`](dashboard/index.html) بعد إعادة تشغيل التجارب (تعتمد على مكتبة بايثون القياسية فقط؛ انظر [`dashboard/README.md`](dashboard/README.md)):

<div dir="ltr">

```bash
cd dashboard
python build.py
```

</div>

### 2. التحقق المباشر من ملفات JSON

يمكن فحص كل إحصائية وردت في الورقة مباشرةً من مجلد [`results/`](results/). على سبيل المثال، لمراجعة معامل الارتباط لسبيرمان في بيانات Adult عبر 10 بذور ($\rho = 0.621$ مقابل $0.152$):

<div dir="ltr">

```bash
python -c "import json; print(json.load(open('results/oracle_i2_adult.json'))['multiseed'])"
```

</div>

</div>

<img src="docs/assets/divider.svg" alt="" width="100%" />

<div dir="rtl">

<a id="installation"></a>
## ⚙️ التثبيت وإعداد البيئة

أُنتجت جميع ملفات `JSON` المنشورة باستخدام **المعالج المركزي فقط (`CPU`)** على إصدار **Python 3.11.9** مع تثبيت الإصدارات الدقيقة للمكتبات في [`fedhetx/requirements.txt`](fedhetx/requirements.txt). وترد التفاصيل الكاملة للعتاد ونظام التشغيل وأزمنة التشغيل في [`fedhetx/ENVIRONMENT.md`](fedhetx/ENVIRONMENT.md).

> [!IMPORTANT]
> **يُعدّ تثبيت الإصدارات وتثبيت خيوط OpenMP شرطاً جوهرياً للتطابق التام للنتائج:**
> 1. **<code dir="ltr">numpy==1.26.4 (&lt;2)</code> و<code dir="ltr">shap==0.44.0</code>:** يستدعي `shap 0.44.0` الدالة `np.obj2sctype` التي أُزيلت في `NumPy 2.0`، ما يؤدي إلى خطأ `AttributeError`؛ كما أن إصدارات `shap 0.5x` غيّرت البنية الداخلية لـ `KernelExplainer`. يُرجى التثبيت دائماً داخل بيئة افتراضية نظيفة.
> 2. **تثبيت خيوط المعالجة (<code dir="ltr">OMP_NUM_THREADS=1</code>):** ينفّذ السكربت `fedhetx/femnist_experiment.py` عمليات اختزال عائمة بدقة `float32` في مكتبة `BLAS` تعتمد دقة تقريبها على عدد خيوط `OpenMP`؛ إذ قد تُزيح التشغيلات متعددة الخيوط قيم $\hat{I}^2$ لكل منطقة بمقدار يصل إلى `0.055`. كما يمنع التثبيت تزاحم خمسة عمال `joblib` متزامنين على المعالجات السداسية النوى.

<details open>
<summary><b>🐧 أنظمة Linux / macOS (bash / zsh)</b></summary>

<div dir="ltr">

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r fedhetx/requirements.txt

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
```

</div>

</details>

<details>
<summary><b>🪟 نظام Windows (PowerShell)</b></summary>

<div dir="ltr">

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r fedhetx/requirements.txt

$env:OMP_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
```

</div>

</details>

### التحقق المبدئي من سلامة البيئة

نفّذ جميع الأوامر **من المجلد الجذري للمستودع** كي يعمل الاستيراد <code dir="ltr">from fedhetx import ...</code> وملف [`conftest.py`](conftest.py) بصورة سليمة:

<div dir="ltr">

```bash
python -m pytest -q
```

</div>

المخرج المتوقع: <code dir="ltr">16 passed</code> (11 اختباراً للمُقدِّرات و5 اختبارات للمعايرة).

> [!TIP]
> قبل إطلاق تجارب `KernelSHAP` الطويلة، تأكد من تطابق بيئة الحِزم العددية لديك مع البيئة المرجعية: يجب أن يُظهر المصنّف الحتمي لبيانات Bank (<code dir="ltr">random_state=0</code>) الدقة <code dir="ltr">acc = 0.9115375197560269</code> (`0.911538`) في كل بذرة داخل [`results/oracle_i2_bank.json`](results/oracle_i2_bank.json) (انظر [`fedhetx/ENVIRONMENT.md`](fedhetx/ENVIRONMENT.md)).

تقوم سكربتات البيانات الحقيقية بجلب مجموعات البيانات العامة تلقائياً عند التشغيل الأول (يتطلب اتصالاً بالإنترنت): **Adult** (`adult` v2)، و**Bank Marketing** (`bank-marketing` v1)، و**German Credit** (`credit-g` v1)، و**MNIST** (`mnist_784` v1) عبر دالة `fetch_openml` في `scikit-learn`، إضافةً إلى بيانات **UCI Heart Disease** (4 مواقع) عبر `urllib.request`.

</div>

<img src="docs/assets/divider.svg" alt="" width="100%" />

<div dir="rtl">

<a id="reproduction"></a>
## 🔬 إعادة إنتاج نتائج الورقة البحثية

الأزمنة المرجعية أدناه مقاسة بالمعالج المركزي فقط (`AMD Ryzen 5 5600H`، 6 أنوية / 12 خيطاً، `Windows 11 Pro`) وفق الأهداف المعرّفة في [`Makefile`](Makefile) و[`fedhetx/ENVIRONMENT.md`](fedhetx/ENVIRONMENT.md):

| المرحلة | هدف `make` | البرامج النصية المُنفّذة (وفق `Makefile`) | الزمن المرجعي |
|---|---|---|---|
| اختبارات الوحدة | <code dir="ltr">make test</code> | <code dir="ltr">pytest -q fedhetx/test_estimators.py fedhetx/test_calibration.py</code> | ~2–7 ثوانٍ |
| الحزمة الاصطناعية | <code dir="ltr">make synthetic</code> | `run_experiments`، `deep_experiments`، <code dir="ltr">prop3_verify --reps 15000</code>، `revision_experiments`، `counterexample` | ~7 دقائق (<code dir="ltr">revision_experiments: 244.8 s</code>) |
| المعايرة الصفرية | <code dir="ltr">make calib</code> | `null_calibration.py` | ~2.8 دقيقة (`167.2 s` مسجّلة) |
| تدقيق البيانات الحقيقية | <code dir="ltr">make real</code> | `real_data_experiment`، `adult_natural`، `bank_experiment`، `heart_experiment`، `fedavg_experiment`، `femnist_experiment`، `real_data_general`، `stability_sweep`، `effect_size_adult`، `cost_timing` | ~45 دقيقة |
| الشبكة العابرة للبيانات | <code dir="ltr">make grid</code> | <code dir="ltr">oracle_i2 --seeds 10</code>، `adult_kruskal`، `bank_oracle_i2`، `heart_oracle_i2` | ~55 دقيقة |
| توليد الرسوم البيانية | <code dir="ltr">make figures</code> | `make_figures`، `make_figures2`، `make_figures3`، `make_fig_mnist`، `make_fig_adult_corrected` | ~35 ثانية |
| **المسار الكامل** | **<code dir="ltr">make reproduce</code>** | يشغّل المراحل الست أعلاه بالتتابع | **~ساعتين** |

التشغيل بأمر واحد عبر GNU `make` مع تثبيت الخيوط:

<div dir="ltr">

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 make reproduce
```

</div>

> [!WARNING]
> **ترتيب توليد الأشكال البيانية:** عند إعادة توليد الرسوم يدوياً دون `make`، تأكّد من تشغيل <code dir="ltr">python fedhetx/make_fig_adult_corrected.py</code> **بعد** <code dir="ltr">python fedhetx/make_figures.py</code>؛ لأن `make_figures.py` يكتب رسماً سابقاً إلى نفس المسار `figs/fig_adult.pdf`. وفي بيئة **Windows** التي قد تفتقر إلى أداة `make`، نفّذ تسلسل الأوامر اليدوي أدناه في `PowerShell`.

<details>
<summary><b>🖥️ التنفيذ اليدوي الكامل (دون الحاجة إلى <code>make</code>)</b></summary>

<div dir="ltr">

```bash
# 1. Unit tests
python -m pytest -q fedhetx/test_estimators.py fedhetx/test_calibration.py

# 2. Synthetic & calibration suites
python fedhetx/run_experiments.py
python fedhetx/deep_experiments.py
python fedhetx/prop3_verify.py --reps 15000
python fedhetx/revision_experiments.py
python fedhetx/counterexample.py
python fedhetx/null_calibration.py

# 3. Real-data audits
python fedhetx/real_data_experiment.py
python fedhetx/adult_natural.py
python fedhetx/bank_experiment.py
python fedhetx/heart_experiment.py
python fedhetx/fedavg_experiment.py
python fedhetx/femnist_experiment.py
python fedhetx/real_data_general.py
python fedhetx/stability_sweep.py
python fedhetx/effect_size_adult.py
python fedhetx/cost_timing.py --seeds 5

# 4. Cross-dataset oracle grid (Supplement Table 1)
python fedhetx/oracle_i2.py --seeds 10
python fedhetx/adult_kruskal.py
python fedhetx/bank_oracle_i2.py
python fedhetx/heart_oracle_i2.py

# 5. Publication PDF figures (always run make_fig_adult_corrected.py last)
python fedhetx/make_figures.py
python fedhetx/make_figures2.py
python fedhetx/make_figures3.py
python fedhetx/make_fig_mnist.py
python fedhetx/make_fig_adult_corrected.py
```

</div>

</details>

### ربط الادعاءات البحثية بالأوامر وملفات المخرجات

| المخرج في الورقة البحثية | الأمر التنفيذي (من الجذر) | الملفات الناتجة |
|---|---|---|
| **الجدول 1** — استرجاع Q1 (الانحياز، `RMSE`، `AUROC`) | <code dir="ltr">python fedhetx/run_experiments.py</code> | [`results/q1.json`](results/q1.json) |
| **المقارِن البايزي لـ Q1** | <code dir="ltr">python fedhetx/bayes_comparator.py</code> | [`results/q1_bayes.json`](results/q1_bayes.json) |
| **نص Q2** — معدلات الحدّ الصفري وتغطية KH | <code dir="ltr">python fedhetx/run_experiments.py</code> | [`results/q2.json`](results/q2.json) |
| **الشكل 2** — (أ) المعايرة الصفرية، (ب) `AUROC` متكافئ الحوسبة | `null_calibration.py`، `revision_experiments.py`، `make_figures3.py` | [`results/null_calibration.json`](results/null_calibration.json)، [`results/revision_experiments.json`](results/revision_experiments.json)، [`figs/fig_revision.pdf`](figs/fig_revision.pdf) |
| **الجدول 2** — مجموعات السمات المُعلَّمة | `real_data_experiment.py`، `fedavg_experiment.py`، `real_data_general.py`، `femnist_experiment.py` | [`results/adult_real.json`](results/adult_real.json)، [`results/fedavg.json`](results/fedavg.json)، `results/real_*.json`، [`results/mnist_fedavg_ig.json`](results/mnist_fedavg_ig.json) |
| **الشكل 3** — كسر الإشارة في Adult عبر 10 بذور | <code dir="ltr">python fedhetx/oracle_i2.py --seeds 10</code>، `make_fig_adult_corrected.py` | [`results/oracle_i2_adult.json`](results/oracle_i2_adult.json)، [`figs/fig_adult.pdf`](figs/fig_adult.pdf) |
| **جدول الملحق** — الشبكة العابرة للبيانات $3 \times 3$ | <code dir="ltr">make grid</code> (أو السكربتات الفردية) | [`results/oracle_i2_adult.json`](results/oracle_i2_adult.json)، [`results/oracle_i2_bank.json`](results/oracle_i2_bank.json)، [`results/oracle_i2_heart.json`](results/oracle_i2_heart.json)، [`results/adult_kruskal.json`](results/adult_kruskal.json) |
| **إعادة تشغيل Bank بميزانية `(5,10)`** | POSIX: <code dir="ltr">R=5 B=10 OUT=oracle_i2_bank_R5B10.json python fedhetx/bank_oracle_i2.py</code> <br> PowerShell: <code dir="ltr">$env:R=5; $env:B=10; $env:OUT='oracle_i2_bank_R5B10.json'; python fedhetx/bank_oracle_i2.py</code> | [`results/oracle_i2_bank_R5B10.json`](results/oracle_i2_bank_R5B10.json) |
| **تدقيق MNIST البصري وبوابة المقدار** | <code dir="ltr">python fedhetx/femnist_experiment.py</code> و<code dir="ltr">python fedhetx/amended_protocol.py</code> | [`results/mnist_fedavg_ig.json`](results/mnist_fedavg_ig.json)، [`results/amended_mnist_gate.json`](results/amended_mnist_gate.json) |
| **الملحق §D** — التحقّق من معدل القضية 3 وشهادة SDP | <code dir="ltr">python fedhetx/prop3_verify.py --reps 15000</code>، <code dir="ltr">python fedhetx/counterexample.py</code> | [`results/prop3_verify.json`](results/prop3_verify.json)، [`results/counterexample.json`](results/counterexample.json) |
| **الاتصال وزمن الخادم والعميل** | <code dir="ltr">python fedhetx/deep_experiments.py</code>، <code dir="ltr">python fedhetx/cost_timing.py --seeds 5</code> | [`results/e8_cost.json`](results/e8_cost.json)، [`results/cost_timing.json`](results/cost_timing.json) |
| **فحوص النسخة النهائية (§E، §G)** | <code dir="ltr">python fedhetx/camera_ready_checks.py summary</code> (بعد `coupling` و`boot` و`fedavg` و`weighted`) | [`results/camera_ready_checks.json`](results/camera_ready_checks.json)، [`results/fedavg_stability10.json`](results/fedavg_stability10.json)، [`results/check_parts/`](results/check_parts/) |
| **حساسية ميزانية التحالف ($m$)** | <code dir="ltr">python fedhetx/remaining_experiments.py m</code> | [`results/capgain_matched.json`](results/capgain_matched.json)، [`results/m_sweep.json`](results/m_sweep.json) |

يتوفّر مرجع تفصيلي لكل سكربت (بما في ذلك اختبارات المتانة وسوء التوصيف وتدقيق المراجع) في [`fedhetx/README.md`](fedhetx/README.md).

</div>

<img src="docs/assets/divider.svg" alt="" width="100%" />

<div dir="rtl">

<a id="results"></a>
## 📊 النتائج الرئيسة والنطاق المنهجي الصادق

### 1. الشبكات الاتحادية الاصطناعية (الحقيقة المرجعية معلومة بالبناء)

تُظهر النتائج عبر `400` تجربة تكرار ($K = 20$، $d = 20$، `6` سمات غير متجانسة بقيمة $\tau^2 = 0.05$، ومتوسط تباين داخلي نموذجي $\bar{v} = 0.154$؛ [`results/q1.json`](results/q1.json)، [`results/q1_bayes.json`](results/q1_bayes.json)):

| المُقدِّر | الانحياز ($\hat{\tau}^2 - \tau^2$) | جذر متوسط مربع الخطأ (`RMSE`) | مساحة الكشف (`AUROC`) | ملاحظات منهجية |
|---|---|---|---|---|
| التشتّت الساذج (`Naive dispersion`) | <code dir="ltr">+0.152</code> | `0.192` | `0.651` | غير منحاز لـ $\tau^2 + \bar{v}$؛ يساوي انحيازه $\bar{v}$ |
| متوسط `SHAP` الاتحادي | <code dir="ltr">+0.046</code> | `0.062` | `0.846` | القاعدة التجميعية المنشورة المرجّحة بحجم العيّنة |
| الانحدار بدلالة الحجم | <code dir="ltr">+0.024</code> | `0.058` | `0.742` | ينحدر بدلالة $1/n_k$ ويغفل تباين المُفسِّر |
| `FedHetX-DL` (ديرسيمونيان–ليرد) | <code dir="ltr">+0.008</code> | `0.041` | `0.869` | مُقدِّر العزوم ذو الصيغة المغلقة |
| `FedHetX-PM` (باول–ماندل) | <code dir="ltr">+0.009</code> | `0.045` | `0.848` | جذر $Q$ المُعمَّم التكراري |
| **`FedHetX-REML`** | **<code dir="ltr">+0.007</code>** | **`0.039`** | **`0.878`** | أفضل مُقدِّر تكراري (`0.878 AUROC`) |
| النموذج البايزي *(HalfNormal(0.5))* | <code dir="ltr">+0.023</code> | `0.047` | `0.884` | مقارِن بايزي خارجي (`q1_bayes.json`) |
| *المرجع المثالي (معرفة تامة بـ $v_k$)* | *<code dir="ltr">+0.001</code>* | *`0.034`* | *`0.922`* | *الحدّ الأعلى النظري عند معرفة $v_k$* |

> [!NOTE]
> **نقطة التقاطع عند تكافؤ ميزانية الحوسبة:** الجدول أعلاه غير متكافئ حوسبياً؛ إذ تستخدم خطوط الأساس متوسط `5` بذور بينما يستخدم `FedHetX` تقييمات $R + B = 25$. وعند فرض الميزانية نفسها تماماً ([`results/revision_experiments.json`](results/revision_experiments.json))، يحقق متوسط `SHAP` الاتحادي `AUROC` بين `0.840–0.854` عند `4–9` تقييمات، و**يتفوّق على `FedHetX` دون نحو `15` تقييماً لكل عميل** (`0.860` مقابل `0.865` عند `15` تقييماً؛ ويبلغ `FedHetX` قيمة `0.893` عند `30` و`0.914` عند `60`).

### 2. الاستدلال الصفري المُعايَر

يؤدي إدخال التقدير الصاخب $\hat{v}_k$ في إحصائية كوكران $Q$ إلى إبطال مرجعها التقاربي $\chi^2_{K-1}$: فعند صحة الفرضية الصفرية ($\tau^2 = 0$ بمستوى دلالة اسمي $\alpha = 5\%$)، تفرط $\chi^2$ في الرفض بنسبة `9.4%–60.1%`، ولا يستطيع إجراء بنجاميني–هوشبيرغ إصلاح قيم $p$ الهامشية المنحازة. وتستعيد محاكاة خط أنابيب التكرار بالتمهيد البارامتري التحكم الاسمي في الحجم (`1,000` تكرار لكل خلية، [`results/null_calibration.json`](results/null_calibration.json)):

| المرجع والميزانية $(R, B)$ | $K = 5$ | $K = 10$ | $K = 20$ | $K = 50$ | معدل `FDR` / القوة عبر عدة سمات ($K=20, (5,20)$) |
|---|---|---|---|---|---|
| $\chi^2$، $(R,B) = (5,20)$ | `9.4%` | `12.9%` | `21.0%` | `27.5%` | `FDR 21.8%` · القوة `64.1%` · الدقة `78.2%` |
| **المُعايَر**، $(R,B) = (5,20)$ | **`6.3%`** | **`7.0%`** | **`9.5%`** | **`8.7%`** | **`FDR 6.6%` · القوة `33.9%` · الدقة `93.4%`** |
| $\chi^2$، $(R,B) = (3,6)$ | `15.8%` | `24.9%` | `36.9%` | `60.1%` | — |
| **المُعايَر**، $(R,B) = (3,6)$ | **`6.4%`** | **`7.1%`** | **`6.8%`** | **`6.1%`** | — |

يرث الاختبار المُعايَر افتراض اعتدالية مكرّرات المُفسِّر (`Assumption 1`): فعند انحراف الضوضاء إلى ذيول ثقيلة ($t_3$) أو توزيع لوغاريتمي طبيعي عند $(5,20)$ و$K=20$، يتراجع الضبط الاسمي للحجم من `8.4%` (غاوسي) إلى `18.0%` ($t_3$) و`23.8%` (لوغاريتمي طبيعي).

### 3. تدقيق البيانات الحقيقية

<div align="center">
  <img src="figs/fig_adult.png" width="820" alt="تتبّع كسر الإشارة في بيانات Adult Census Income" />
  <br />
  <sub><em><b>بيانات Adult Census</b> (10 قطاعات مهنية، 10 بذور؛ <a href="results/oracle_i2_adult.json"><code>results/oracle_i2_adult.json</code></a>). اليسار: كسر الإشارة I&#770;&sup2; في FedHetX مقابل مرجع عالي الميزانية (متوسط سبيرمان &rho; = 0.62 مقابل 0.15 للتشتت الساذج المُطبَّع في اللوحة اليمنى، متفوّقاً في 10 من أصل 10 بذور).</em></sub>
</div>

<br />

<div align="center">
  <img src="figs/fig_mnist.png" width="820" alt="تدقيق شبكة FedAvg على MNIST باستخدام Integrated Gradients" />
  <br />
  <sub><em><b>شبكة FedAvg MLP على MNIST</b> (25 جولة، دقة 0.927، تقسيم غير متماثل Dirichlet &alpha; = 0.5 لـ K = 10 عملاء، Integrated Gradients عبر شبكة 7&times;7؛ <a href="results/mnist_fedavg_ig.json"><code>results/mnist_fedavg_ig.json</code></a>). تُظهر اللوحات: <b>(a)</b> متوسط مقدار الإسناد، <b>(b)</b> كسر الإشارة الخالي من المقياس I&#770;&sup2; (يبقى مرتفعاً حتى في زوايا الخلفية شبه الصفرية)، و<b>(c)</b> المناطق المُعلَّمة بعد BH (25 منطقة وفق الاختبار غير المعاير في هذه الصورة المولّدة مسبقاً؛ في حين يُصدّر <code>make_fig_mnist.py</code> الملف <code>figs/fig_mnist.pdf</code> بالاختبار المعاير مقلّصاً الإشارات إلى 8 مع إبقاء المنطقة المحقونة 18 عند p<sub>adj,cal</sub> = 0.006، ويضيف <code>amended_protocol.py</code> بوابة المقدار g = 0.05 ليقتصر التحديد على 5 مناطق تتضمّن المنطقة المحقونة).</em></sub>
</div>

### 4. النطاق المنهجي الصادق (مصفوفة الأهداف المرجعية $3 \times 3$)

لأن مجموعات البيانات الحقيقية تفتقر إلى معرفة القيمة الحقيقية لـ $\tau^2$، تُقيَّم المُقدِّرات مقابل ثلاثة أهداف مرجعية عبر ثلاث شبكات (**Adult** $K=10$، و**Heart** $K=4$، و**Bank** $K=11$)—مع الإفصاح الصريح عن كل خلية يخسر فيها `FedHetX` (معامل ارتباط سبيرمان $\rho$، [`supplementary.pdf`](supplementary.pdf)):

| الهدف المرجعي | `Adult` ($K=10$) <br> `FedHetX` مقابل التشتّت الساذج | `Heart` ($K=4$) <br> `FedHetX` مقابل التشتّت الساذج | `Bank` ($K=11$) <br> `FedHetX` مقابل التشتّت الساذج | دلالة الهدف المرجعي |
|---|---|---|---|---|
| **كسر الإشارة ($I^2_{\text{ref}}$)** *(هدف FedHetX)* | ![Win](https://img.shields.io/badge/Win-0.621_vs_0.152-10B981?style=flat-square) | ![Win](https://img.shields.io/badge/Win-0.523_vs_0.273-10B981?style=flat-square) | ![Loss](https://img.shields.io/badge/Loss-0.199_vs_0.368-F43F5E?style=flat-square) <br> *(0.310 مقابل 0.387 عند `R=5,B=10`)* | نسبة التباين عبر العملاء الراجعة إلى $\tau^2$ الحقيقية |
| **مقدار الإسناد الخام** | ![Loss](https://img.shields.io/badge/Loss-%E2%88%920.133_vs_0.914-F43F5E?style=flat-square) | ![Loss](https://img.shields.io/badge/Loss-%E2%88%920.030_vs_0.820-F43F5E?style=flat-square) | ![Loss](https://img.shields.io/badge/Loss-%E2%88%920.177_vs_0.937-F43F5E?style=flat-square) | التشتت الخام لإسنادات السمات المُعاد حسابه بميزانية أعلى |
| **إزاحة فضاء المدخلات (`Kruskal H`)** | ![Win](https://img.shields.io/badge/Win-%2B0.414_vs_%E2%88%920.271-10B981?style=flat-square) | ![Loss](https://img.shields.io/badge/Loss-%E2%88%920.223_vs_%2B0.007-F43F5E?style=flat-square) | ![Win](https://img.shields.io/badge/Win-%2B0.288_vs_%2B0.115-10B981?style=flat-square) | اختلاف توزيع السمات غير المعلمي بين العملاء (لا يرتبط تعريفياً بأيٍّ من المُقدِّرَين) |

وبشأن **تراجع الأداء في هدف كسر الإشارة لبيانات Bank**: أُجري التدقيق الافتراضي بأضعف ميزانية تكرار `(R,B) = (3,6)`. وعند الترقية إلى `(5,10)` ([`results/oracle_i2_bank_R5B10.json`](results/oracle_i2_bank_R5B10.json))، يرتفع التتبّع من `0.199` إلى **`0.310`** (مقابل `0.387` للتشتّت الساذج)، وينخفض الانحراف المعياري عبر البذور من `0.293` إلى `0.166` وتختفي البذرة السالبة—لكن الترتيب لا ينعكس.

</div>

<img src="docs/assets/divider.svg" alt="" width="100%" />

<div dir="rtl">

<a id="library-usage"></a>
## 📦 مكتبة المُقدِّرات المستقلة والاختبارات

تُفصل مُقدِّرات التحليل التلوي الأساسية ([`fedhetx/estimators.py`](fedhetx/estimators.py)) وإجراءات المعايرة الصفرية ([`fedhetx/calibration.py`](fedhetx/calibration.py)) عن سكربتات التجارب بالكامل، ولا تفرض أي قيود على `shap` أو `numpy<2` (تعمل بسلاسة على <code dir="ltr">numpy &gt;= 1.24</code> و`scipy`).

### مرجع واجهة البرمجة الرئيسة (`API`)

| الدالة / الرمز | الوحدة البرمجية | الوظيفة |
|---|---|---|
| <code dir="ltr">compute_reml_i2(y, v)</code> | `fedhetx` (`estimators.py`) | حساب $\hat{\tau}^2$ عبر REML و$v_{\text{typ}} = \bar{v}$ وكسر الإشارة $I^2 = \hat{\tau}^2 / (\hat{\tau}^2 + v_{\text{typ}})$ باستدعاء واحد |
| <code dir="ltr">reml_tau2(y, v)</code>، <code dir="ltr">dl_tau2(y, v)</code>، <code dir="ltr">pm_tau2(y, v)</code> | `fedhetx` (`estimators.py`) | مُقدِّرات REML وDerSimonian–Laird وPaule–Mandel للتباين $\hat{\tau}^2$ |
| <code dir="ltr">cochran_q(y, v)</code> / <code dir="ltr">cochran_Q(y, v)</code> | `fedhetx` (`estimators.py`) | إحصائية كوكران للتجانس وقيمة $p$ (<code dir="ltr">(Q, p)</code> أو <code dir="ltr">(Q, df, p)</code>) |
| `pooled_mean`، `knapp_hartung_ci`، `wald_mu_ci` | `fedhetx` (`estimators.py`) | المتوسط الإجماعي المُرجَّح $\hat{\mu}$ وفترات ثقته |
| `qprofile_tau2_ci`، `reml_profile_tau2_ci` | `fedhetx` (`estimators.py`) | فترات ثقة `Q-profile` و`REML profile-likelihood` للتباين $\tau^2$ |
| `calibrated_q_test`، `calibrated_flags`، `benjamini_hochberg` | `fedhetx.calibration` | اختبار $Q$ المُعايَر بالتمهيد البارامتري مع تصحيح بنجاميني–هوشبيرغ |

### مثال بايثون عملي وقابل للتشغيل

<div dir="ltr">

```python
import numpy as np
from fedhetx import compute_reml_i2, cochran_q
from fedhetx.calibration import calibrated_flags

rng = np.random.default_rng(0)
Y = rng.normal(0.5, 0.2, size=(10, 5))          # (K, d) client mean attributions
Sigma = rng.uniform(0.01, 0.04, size=(10, 5))   # (K, d) finite-sample variance split
Omega = rng.uniform(0.005, 0.02, size=(10, 5))  # (K, d) explainer reseed variance
V = Sigma + Omega / 5                           # R = 5 reseeds

for j in range(5):
    q_stat, p_val = cochran_q(Y[:, j], V[:, j])
    tau2, v_typ, i2 = compute_reml_i2(Y[:, j], V[:, j])
    print(f"feature {j}: Q={q_stat:.2f} (chi2 p={p_val:.4f})  tau2={tau2:.4f}  I^2={i2:.1%}")

cal = calibrated_flags(Y, Sigma, Omega, R=5, B=10, alpha=0.05, n_boot=2000, seed=0)
print("Calibrated BH flags:", cal["flag_cal"])
```

</div>

### تشغيل اختبارات الوحدة

تعمل حزمتا الاختبار من الجذر مباشرةً (بفضل [`conftest.py`](conftest.py)) أو بصورة مستقلة:

<div dir="ltr">

```bash
make test
# or directly:
python -m pytest -q fedhetx/test_estimators.py fedhetx/test_calibration.py
```

</div>

- [`fedhetx/test_estimators.py`](fedhetx/test_estimators.py): **11 اختبار صحّة تحليلي** يتحقق من تطابق معادلات كوكران وDerSimonian–Laird الجبرية المغلقة، ومعادلة تعريف Paule–Mandel، والرتابة، والبتر عند الصفر، واختبار ميل الحد الصفري في REML، وحصر فترات الثقة، واتساع Knapp–Hartung مقارنةً بـ Wald، والتحقّق من صحة المدخلات.
- [`fedhetx/test_calibration.py`](fedhetx/test_calibration.py): **5 اختبارات للمعايرة** تتحقق من رتابة تصحيح BH، وأيلولة التوزيع الصفري إلى $\chi^2_{K-1}$ عند $R, B \to \infty$، وتحفّظ الاختبار عند تذبذب $\hat{v}_k$، وضبط الحجم الاسمي عند $\tau^2 = 0$، والحد الأدنى غير الصفري لقيمة $p$ ($1 / (n_{\text{boot}} + 1)$).

</div>

<img src="docs/assets/divider.svg" alt="" width="100%" />

<div dir="rtl">

<a id="limitations"></a>
## ⚠️ القيود المنهجية واستكشاف الأخطاء وحلّها

### حدود النطاق المنهجي الموثّقة

| القيد المنهجي | الأثر المرصود والدليل في المستودع | المعالجة المقترحة |
|---|---|---|
| **ميزانيات التكرار المنخفضة ($< 15$ تقييماً/عميل)** | عند توحيد ميزانية الحوسبة، يتفوّق متوسط `SHAP` الاتحادي على `FedHetX` دون نحو `15` تقييماً لكل عميل ([`results/revision_experiments.json`](results/revision_experiments.json)) | اعتماد $R + B \ge 15$ (مثل `(5,10)` أو `(5,20)`) عند تدقيق عدم التجانس |
| **ذيول التوزيعات غير الغاوسية** | تحت ضوضاء $t_3$ أو اللوغاريتمي الطبيعي، يتراجع ضبط الحجم الصفري المعاير من `8.4%` إلى `18.0%–23.8%` ([`results/null_calibration.json`](results/null_calibration.json)) | فحص توزيعات المكرّرات وتوخي الحذر في التمهيد البارامتري مع الذيول الثقيلة |
| **تضخّم $I^2$ في السمات شبه الصفرية** | قد تُظهر مناطق الخلفية ذات الإسناد الضئيل قيماً مرتفعة لـ $\hat{I}^2$ وإشارات BH زائفة ([`results/mnist_fedavg_ig.json`](results/mnist_fedavg_ig.json)) | تطبيق بوابة المقدار (<code dir="ltr">g = 0.05</code>) من [`fedhetx/amended_protocol.py`](fedhetx/amended_protocol.py) |
| **تذبذب السمات الحدية عبر البذور** | تسجل تشغيلات FedAvg الفردية معامل جاكارد بين `0.375` و`0.63` على السمات الحدية ([`results/amended_adult_stability.json`](results/amended_adult_stability.json)) | تجميع الإشارات عبر $\ge 5$ بذور بعتبة استقرار `0.8` (<code dir="ltr">amended_jaccard = 1.0</code>) |
| **الحد الصفري عند صِغَر $K$ وبيانات `Bank`** | عند $K = 5$ يبلغ REML الحدّ $\tau^2 = 0$ بنسبة `18.3%` (`results/q2.json`)؛ وفي `Bank` يتأخر عن التشتّت الساذج حتى عند `(5,10)` (`0.310` مقابل `0.387`) | الإبلاغ عن `reml_at_boundary` وفترات `Q-profile` ومراجعة مصفوفة $3 \times 3$ |

### استكشاف الأخطاء الشائعة وحلّها

| العَرَض / رسالة الخطأ | السبب الجذري | الحل |
|---|---|---|
| <code dir="ltr">AttributeError: module 'numpy' has no attribute 'obj2sctype'</code> | تشغيل `shap==0.44.0` فوق `NumPy >= 2.0` | إنشاء بيئة افتراضية جديدة وتثبيت `fedhetx/requirements.txt` (`numpy==1.26.4`) |
| انحراف $\hat{I}^2$ في `femnist_experiment.py` بمقدار يصل إلى `0.055` أو بطء المعالج | اختلاف ترتيب جمع `float32` في BLAS متعدد الخيوط وتزاحم `joblib` | ضبط `OMP_NUM_THREADS=1` و`OPENBLAS_NUM_THREADS=1` و`MKL_NUM_THREADS=1` قبل التشغيل |
| ظهور رسم غير صحيح في `figs/fig_adult.pdf` بعد البناء اليدوي | يعيد السكربت `make_figures.py` الكتابة فوق `figs/fig_adult.pdf` | تشغيل <code dir="ltr">python fedhetx/make_fig_adult_corrected.py</code> **بعد** `make_figures.py` دائماً |
| فشل جمع الاختبارات في `pytest` إذا سُمّيت الحزمة `code/` | تتعارض تسمية `code/` مع وحدة `code` القياسية في بايثون | الإبقاء على اسم المجلد `fedhetx/` وتشغيل `pytest` من الجذر عبر [`conftest.py`](conftest.py) |
| خطأ تنزيل البيانات عند التشغيل الأول | تجلب السكربتات بيانات OpenML وUCI Heart من الإنترنت عند أول تشغيل | توفير اتصال بالإنترنت في التشغيل الأول (تُخزَّن لاحقاً في التخزين المؤقت المحلي لـ `scikit-learn`) |

</div>

<img src="docs/assets/divider.svg" alt="" width="100%" />

<div dir="rtl">

<a id="repository-layout"></a>
## 🗂️ هيكل المستودع

<div dir="ltr">

```text
.
├── docs/assets/            # Animated SVG hero banners, protocol GIF, section dividers, language buttons
├── fedhetx/                # Estimators, calibrated null, experiment pipelines, figure builders, tests
│   ├── __init__.py         # Package exports (REML, DL, PM, Cochran's Q, CIs)
│   ├── estimators.py       # Univariate random-effects meta-analysis library (no shap dependency)
│   ├── calibration.py      # Parametric-bootstrap null for Q + Benjamini–Hochberg
│   ├── requirements.txt    # Pinned reproduction environment (numpy==1.26.4, shap==0.44.0)
│   ├── ENVIRONMENT.md      # Reference hardware, OS, determinism & thread-pinning specification
│   └── README.md           # Full script-by-script reproduction reference
├── results/                # Pre-computed JSON artifacts backing every paper & supplement claim
├── figs/                   # Publication PDFs and pre-rendered PNGs
├── dashboard/              # Self-contained offline companion (index.html, build.py, template.html, README.md)
├── supplementary.pdf       # Camera-ready proofs and extended experiments
├── conftest.py             # Adds fedhetx/ to sys.path for root-level pytest discovery
├── Makefile                # One-command reproduction targets (test, synthetic, calib, real, grid, figures)
├── README.md               # English documentation
├── README.ar.md            # Arabic documentation (this file)
└── LICENSE                 # MIT License
```

</div>

</div>

<img src="docs/assets/divider.svg" alt="" width="100%" />

<div dir="rtl">

<a id="citation"></a>
## 📝 الاستشهاد والمساهمة والرخصة

### صيغة الاستشهاد المرجعي (BibTeX)

إذا استفدت من هذه الشيفرة أو البروتوكول أو مخرجات التجارب في أبحاثك، يُرجى الاستشهاد بالورقة العلمية التالية:

<div dir="ltr">

```bibtex
@inproceedings{fedhetx2027,
  title     = {Federated Explanations Are a Meta-Analysis: Separating Signal from Noise in Client Disagreement},
  author    = {Ahmad, Adeel and Akarma, Ali and Arief, Mansur},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

</div>

### المساهمة والرخصة

نرحّب بالمساهمات وبلاغات الأخطاء وفحوص إعادة الإنتاج. قبل إرسال أي تعديلات، يُرجى تشغيل <code dir="ltr">python -m pytest -q</code> (للتحقّق من نجاح جميع الاختبارات الـ `16`) والتأكد من سلامة بناء اللوحة التفاعلية عبر <code dir="ltr">cd dashboard && python build.py</code>.

يُتاح هذا المشروع بموجب **رخصة MIT** — راجع ملف [`LICENSE`](LICENSE).

</div>

<br />

<div align="center">
  <img src="docs/assets/footer-banner-ar.svg" alt="FedHetX — المسار الرئيسي لمؤتمر AAAI 2027" width="100%" />
</div>
