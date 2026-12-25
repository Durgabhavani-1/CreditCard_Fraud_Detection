# Windows setup — Telugu-English

## 1. Project extract
ZIP download chesi Extract All cheyyi. Existing repository lo old notebook delete
cheyyalsina avasaram ledu. First new project separate folder lo run chesi check cheyyi.

PowerShell lo extracted FraudShield folder open cheyyi. Example:

```powershell
cd "$HOME\Downloads\FraudShield"
Get-ChildItem
py -3.12 --version
git --version
```

Path different unte actual path use cheyyi. app.py, train.py, requirements.txt
kanipinchali. Python command fail ayithe Python 3.12 install chesi terminal reopen cheyyi.

## 2. Dependencies and app
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```
Browser lo http://localhost:8501 open cheyyi. Terminal close cheyyakudadhu.
Demo automatically synthetic data meedha train avuthundi.

## 3. Original data training
App stop (Ctrl+C). Old notebook lo use chesina creditcard_2023.csv file ni
data folder lo copy cheyyi. Data template file actual training CSV kaadu.
```powershell
Get-ChildItem data
.\.venv\Scripts\python.exe train.py --data data/creditcard_2023.csv
Get-Content artifacts/fraudshield.metrics.json
.\.venv\Scripts\python.exe -m streamlit run app.py
```
Sidebar lo Saved local model select cheyyi. Real CSV results matrame resume lo
actual evaluation ani pettali. Synthetic demo scores real model scores kaavu.

## 4. GitHub update without losing old work
Easy method: original GitHub repo fresh clone chesi, extracted FraudShield folder
*contents* ni clone root lo copy cheyyi. Old notebook and other useful files
preserve cheyyi. Hidden folders .streamlit and .github kuda copy cheyyi.
Existing README and .gitignore unte compare/merge cheyyi. Existing ignore rules
remove cheyyaku. .venv, artifacts and private CSV copy cheyyaku.

```powershell
cd "$HOME\Downloads"
git clone https://github.com/Durgabhavani-1/CreditCard_Fraud_Detection.git FraudShield-GitHub
cd FraudShield-GitHub
git status
git switch -c fraudshield-upgrade
```

Files copy ayyaka:
```powershell
git status --short
git add --dry-run .
```
Check secrets, dataset, model binaries, .venv stage avvakudadhu. Already tracked
old files are not protected just by .gitignore; inspect and address separately.
```powershell
git add .
git diff --cached --stat
git commit -m "Upgrade fraud detection into FraudShield Streamlit application"
git push -u origin fraudshield-upgrade
```
GitHub lo compare and pull request create cheyyi. Existing default branch ki merge
cheyyadaniki mundu changes review cheyyi. Force push cheyyaku.

## 5. Free demo deployment
https://share.streamlit.io lo sign in, New app, repo select, merged default branch
select, main file app.py, Advanced settings Python 3.12, Deploy. Public URL
successful launch ayyake vastundi. Opening and testing chesaka resume lo link pettu.
Default public app synthetic demo; original dataset and trained artifact local ga untayi.

## 6. Common errors
- py not recognized: Python 3.12 install cheyyi, launcher option enable cheyyi.
- ModuleNotFoundError: same venv Python tho pip install -r requirements.txt.
- Port already in use: run with --server.port 8502, open localhost:8502.
- Missing required columns: V1 to V28, Amount, training ki Class exact header names.
- Model version mismatch: requirements reinstall, train.py rerun.
- Streamlit cloud dependency failures: set Python 3.12; check build logs.
