# 1. overview:

### <p dir="rtl" align="justify">اطلاعات مجموعه داده:</p>

##### <p dir="rtl" align="justify">1. [منبع](https://archive.ics.uci.edu/dataset/477/real+estate+valuation+data+set): مخزن یادگیری ماشین uci </p>
##### <p dir="rtl" align="justify">2. موقعیت: منطقه سیندیان، شهر نیو تایپه، تایوان</p>
##### <p dir="rtl" align="justify">3. نمونه‌ها: 414 ملک</p>
##### <p dir="rtl" align="justify">4. تقسیم داده: 80% آموزش (331 نمونه)، 20% آزمون (83 نمونه)</p>

### <p dir="rtl" align="justify">ویژگی‌های استفاده شده:</p>

| Feature | Description | Type | Correlation with Price |
| :--- | :--- | :--- | :--- |
| convenience_stores | Number of convenience stores in area | Integer | +0.571 |
| latitude | Geographic coordinate | Continuous | +0.546 |
| transaction_date | Date of transaction | Continuous | +0.088 |
| distance_to_mrt | Distance to nearest MRT station | Continuous | -0.674 |
| house_age | Age of the house in years | Continuous | -0.211 |


| ویژگی | توضیحات | نوع | همبستگی با قیمت |
| :--- | :--- | :--- | :--- |
| convenience_stores | تعداد فروشگاه‌های سیار (سوپرمارکت‌های محلی) در منطقه | عدد صحیح | 0.571+ |
| latitude | مختصات جغرافیایی (عرض جغرافیایی) | پیوسته | 0.546+ |
| transaction_date | تاریخ معامله | پیوسته | 0.088+ |
| distance_to_mrt | فاصله تا نزدیک‌ترین ایستگاه مترو | پیوسته | 0.674- |
| house_age | سن ملک (سال) | پیوسته | 0.211+ |


# 2. linear regression:

<p dir="rtl" align="justify">با استفاده از مدل رگرسیون خطی، این پروژه به پیش‌بینی قیمت خانه‌ها در شهر نیو تایپِی تایوان پرداخته است. تحلیل انجام‌شده نشان می‌دهد که این مدل با بهره‌گیری از پنج ویژگی کلیدی، موفق به پیش‌بینی قیمت املاک با دقت ۶8.3٪ شده است.</p>
<p dir="rtl" align="justify">بر اساس یافته‌ها، فاصله تا ایستگاه‌های مترو و تعداد فروشگاه‌های اطراف، مهم‌ترین عوامل تأثیرگذار بر قیمت‌گذاری املاک شناسایی شده‌اند. </p>

<img src="https://github.com/shahrokh-rhmani/real-estate-regression/blob/main/doc/img/linear-regression/1.png" alt="" width="400"/>
<img src="https://github.com/shahrokh-rhmani/real-estate-regression/blob/main/doc/img/linear-regression/2.png" alt="" width="400"/>

# 3. nonlinear regression:

### <p dir="rtl" align="justify">ویژگی‌های غیرخطی ایجاد شده:</p>

| ویژگی | نوع | توضیح |
|-------|-----|-------|
| distance_to_mrt_squared | درجه دوم | رابطه غیرخطی با فاصله از مترو |
| distance_to_mrt_log | لگاریتمی | تبدیل مقیاس فاصله |
| house_age_squared | درجه دوم | رابطه غیرخطی با سن ساختمان |
| stores_squared | درجه دوم | رابطه غیرخطی با تعداد فروشگاه‌ها |
| location_score | تعاملی | اثر ترکیبی مختصات جغرافیایی |
| age_stores_interaction | تعاملی | اثر متقابل سن و تعداد فروشگاه‌ها |


### <p dir="rtl" align="justify">مدل‌های غیرخطی استفاده شده:</p>
<p dir="rtl" align="justify">1. جنگل تصادفی (Random Forest)</p>
<p dir="rtl" align="justify">2. ماشین بردار پشتیبان با هسته RBF (SVM RBF)</p>
<p dir="rtl" align="justify">3. درخت تصمیم (Decision Tree)</p>
<p dir="rtl" align="justify">4. رگرسیون چندجمله‌ای (Polynomial Regression)</p>

### <p dir="rtl" align="justify">نتایج و مقایسه مدل‌ها:</p>

| مدل                   | R² Score | RMSE  | MAE  | رتبه   |
|-----------------------|----------|-------|------|--------|
| Random Forest         | 0.8155   | 5.56  | 3.82 | اول    |
| Decision Tree         | 0.7658   | 6.27  | 4.75 | دوم    |
| SVM RBF               | 0.6657   | 7.49  | 5.21 | سوم    |
| Polynomial Regression | -1.7318  | 21.41 | 7.78 | چهارم  |


<img src="https://github.com/shahrokh-rhmani/real-estate-regression/blob/main/doc/img/nonlinear-regression/1.png" alt="" width="400"/>
<img src="https://github.com/shahrokh-rhmani/real-estate-regression/blob/main/doc/img/nonlinear-regression/2.png" alt="" width="400"/>

# <p dir="rtl" align="justify">4. نتیجه‌گیری نهایی:</p>

<p dir="rtl" align="justify">روابط غیرخطی در داده‌های املاک نقش حیاتی دارند و مدل‌های خطی ساده نمی‌توانند به طور کامل این پیچیدگی‌ها را مدل‌سازی کنند. Random Forest با دقت 81.55% به عنوان بهترین مدل شناسایی شد که13.24% بهبود نسبت به رگرسیون خطی نشان می‌دهد.</p>


# 4. run project:

### 1. Create a virtual environment in project root not src/ (windows):
```
python -m venv venv
.\venv\Scripts\activate
```

### or
### Create a virtual environment in project root not src/ (linux)
```
python3 -m venv venv
source venv/bin/activate
```

### 2.  Install requirements
```
pip install -r requirements.txt
```

### 3. linear regression:
```
cd src
```
### windows
```
python .\linear_regression_real_estate.py
```

### 4. nonlinear regression:
### windows
```
python .\nonlinear_regression_real_estate.py
```
