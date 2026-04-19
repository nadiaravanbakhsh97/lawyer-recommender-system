import datetime as dt
import pandas as pd

from geopy.geocoders import Nominatim

data = pd.read_csv('files/lawyers.csv', encoding='utf-8')

df = data.copy()
df = df.drop('description', axis=1)

df['shahre_daftar_fa'] = df['shahre_daftar']

df.replace({'shahre_daftar': {'اصفهان': 'Isfahan', 'تهران': 'Tehran', 'خمینی شهر': 'Khomeynishahr', 'خمینی شهر': 'khomeynishahr', 'یاسوج': 'yasuj', 'بهارستان': 'Isfahan,Baharestan', 'نجف آباد': 'Najafabad', 'کرج': 'Karaj', 'تالش': 'Gilan,Talesh', 'قایم شهر': 'Qaemshahr', 'تفت': 'Yazd,Taft', 'تنکابن': 'Tonekabon', 'جاجرم': 'Jajarm', 'شیراز': 'Shiraz', 'مرودشت': 'Marvdasht',
                              'شاهین شهرومیمه': 'Shahin Shahr', 'ساری': 'Sari', 'رامسر': 'Ramsar', 'همدان': 'Hamedan', 'تبریز': 'Tabriz', 'اهواز': 'Ahvaz', 'بندرعباس': 'Bandarabbas', 'امل': 'Amol', 'بوشهر': 'Bushehr', 'کامیاران': 'Kamyaran', 'مریوان': 'Marivan', 'سنندج': 'Sanandaj', 'سقز': 'Saqez', 'دیواندره': 'Divandarreh', 'قروه': 'Qorveh',
                              'یزد': 'Yazd', 'بردسیر': 'Bardsir',  'اراک': 'Arak', 'مشهد': 'Mashhad', 'سبزوار': 'Sabzevar', 'کیش': 'Kish Island', 'فولاد شهر': 'Fuladshahr', 'اذر شهر': 'Azarshahr', 'ابدانان': 'Abdanan', 'ابادان': 'Abadan', 'اسلامشهر': 'Eslamshahr', 'بافت': 'Baft', 'کرمانشاه': 'Kermanshah',
                              'اران و بیدگل': 'Aran va Bidgol', 'اردبیل': 'Ardabil', 'اردکان': 'Ardakan', 'ارومیه': 'Urmia', 'ارزوییه': 'Orzueeyeh', 'استارا': 'Astara', 'اسفراین': 'Esfarayen', 'اسکو': 'Osku', 'اسلام اباد غرب': 'Eslamabad-e-Gharb', 'الشتر': 'Aleshtar', 'الونی': 'Khanmirza', 'الیگودرز': 'Aligudarz', 'اندیشه': 'Andisheh', 'اندیمشک': 'Andimeshk', 'اهرم': 'Ahram',
                              'ایلام': 'Ilam', 'بابک': 'Shahrebabak', 'بابلسر': 'Babolsar', 'بانه': 'Baneh', 'بجنورد': 'Bojnurd', 'برخوار': 'Borkhar', 'بردسیر': 'Bardsir', 'بروجرد': 'Borujerd', 'بندر امام خمینی': 'Bandar Imam Khomeini', 'بندر لنگه': 'Bandar-e Lengeh', 'بهبهان': 'Behbahan', 'بوکان': 'Bukan', 'بیرجند': 'Birjand', 'پارس اباد': 'Parsabad', 'پاکدشت': 'Pakdasht', 'پلدختر': 'Pol-e Dokhtar',
                              'پیرانشهر': 'Piranshahr', 'تربت حیدریه': 'Torbat-e Heydariyeh', 'تفرش': 'Tafresh', 'جهرم': 'Jahrom', 'چالوس': 'Chalus', 'خدا بنده': 'Khodabandeh', 'خرم اباد': 'Khorramabad', 'خرمدره': 'Khorramdarreh', 'خرمشهر': 'Khorramshahr', 'خلخال': 'Khalkhal', 'دامغان': 'Damghan', 'دزفول': 'Dezful', 'دشتی': 'Dashti', 'دلیجان': 'Delijan', 'دهاقان': 'Dehaqan', 'دماوند': 'Damavand',
                              'زنجان': 'Zanjan', 'ساوه': 'Saveh', 'سپیدان': 'Sepidan', 'سراب': 'Sarab', 'سرخس': 'Sarakhs', 'سوسنگرد': 'Borkhar', 'شاهین دژ': 'Shahin Dej', 'شفت': 'Shaft', 'شمیرانات': 'Shemiranat', 'شهرضا': 'Shahreza', 'شهرکرد': 'Shahrekord', 'شهریار': 'Shahriar', 'شوش': 'Shush', 'شیروان': 'Shirvan', 'صفی اباد': 'Safiabad', 'فارسان': 'Farsan',
                              'دیواندره': 'Divandarreh', 'رامهرمز': 'Ramhormoz', 'راور': 'Ravar', 'رباط کریم': 'Robat Karim', 'رشت': 'Rasht', 'رفسنجان': 'Rafsanjan', 'رود سر': 'Rudsar', 'رودبارجنوب': 'Rudbar-e Jonubi', 'رودهن': 'Rudehen', 'ریوش': 'Riyush', 'زاهدان': 'Zahedan', 'زرقان': 'Zarghan', 'زرند': 'Zarand', 'زرین شهر': 'Zarinshahr',
                              'فردوس': 'Ferdows', 'فردیس': 'Fardis', 'فریدن': 'Fereidan', 'فسا': 'Fasa', 'فلاورجان': 'Falavarjan', 'فیض اباد': 'Feyzabad', 'قروه': 'Qorveh', 'قزوین': 'Ghazvin', 'قم': 'Qom', 'کازرون': 'Kazerun', 'کاشان': 'Kashan', 'کردکوی': 'Kordkuy', 'کلاچای': 'Kelachay', 'کمیجان': 'Komijan', 'کهگیلویه': 'Kohgiluyeh', 'کنگاور': 'Kangavar',
                              'کوار': 'Kavar', 'کوثر': 'Kowsar', 'کوهپایه': 'Kuhpayeh', 'کوهدشت': 'Kuhdasht', 'گچساران': 'Gachsaran', 'گرگان': 'Gorgan', 'گلپایگان': 'Golpayegan', 'گرمسار': 'Garmsar', 'گناباد': 'Gonabad', 'گناوه': 'Bandar Ganaveh', 'گنبد کاووس': 'Gonbad-e Kavus', 'گیلان غرب': 'Gilan-e Gharb', 'لار': 'Lar', 'لاهیجان': 'Lahijan', 'مراغه': 'Maragheh', 'ماسال': 'Masal',
                              'لردگان': 'Lordegan', 'مبارکه': 'Mobarakeh', 'محلات': 'Mahallat', 'محمود اباد': 'Mahmudabad', 'مرند': 'Marand', 'ملایر': 'Malayer', 'ممسنی': 'Mamasani', 'مهاباد': 'Mahabad', 'مهریز': 'Mehriz', 'میاندواب': 'Miandoab', 'میانه': 'Miyaneh', 'میناب': 'Minab', 'نطنز': 'Natanz', 'نکا': 'Neka', 'نوراباد': 'Nurabad', 'بندرانزلی ': 'Bandar Anzali',
                              'نی ریز': 'Neyriz', 'نیشابور': 'Neyshabur', 'هادیشهر': 'Hadishahr', 'ورامین': 'Varamin', 'نجف اباد': 'NajafAbad',
                              }}, regex=True, inplace=True)


df.replace({'shahre_daftar': {'خمین': 'Khomeyn', 'نور': 'Mazandaran,Nur', 'کرمان': 'Kerman', 'بابل': 'Babol',
           'ری': 'Shahr-e-Rey', 'اهر': 'Ahar', 'رودبارقصران': 'Fasham', 'خدابنده': 'Khodabandeh'}}, regex=True, inplace=True)

nom = Nominatim(user_agent='myencoder', timeout=10)

df["Address"] = df["shahre_daftar"] + ", " + "Iran"
try:
    df["cordinates"] = df["Address"].apply(nom.geocode)
    df["Latitude"] = df["cordinates"].apply(
        lambda x: x.latitude if x != None else None)
    df["longitude"] = df["cordinates"].apply(
        lambda x: x.longitude if x != None else None)
except ZeroDivisionError:
    df["cordinates"] = ''
    df["Latitude"] = ''
    df["longitude"] = ''

df['university_num'] = df['university_num'].fillna(2)
df['survey_point_average'] = df['survey_point_average'].fillna(4.42)
df['survey_point_count'] = df['survey_point_count'].fillna(0)

df['Experience'] = (dt.datetime.today(
) - pd.to_datetime(df['date_license'], dayfirst=True,format='mixed')).astype('timedelta64[s]')

keywords = [
    'اجراییات', 'اسناد رسمی و تجاری', 'اعسار',
    'تعزیرات و مجازات های بازدارنده',
    'جرایم علیه اخلاق و عفت عمومی', 'حدود', 'خانواده',
    'داوری', 'دعاوی اقتصادی', 'دعاوی راهنمایی و رانندگی',
    'دیات', 'دیوان عدالت اداری', 'قصاص',
    'مطالبه خسارت', 'استارتاپ ها و شرکت های دانش بنیان',
    'حقوق مالکیت فکری', 'دعاوی رایانه ای',
    'تملک اپارتمان ها', 'شهرداری', 'عقود و معاملات',
    'ملکی', 'موجر و مستاجر', 'ارث و وصیت',
    'امور بین الملل', 'بازرگانی صادرات و واردات',
    'تعزیرات حکومتی', 'مطالبه مهریه'
]

def encode_cooperations(text):
    text = str(text)
    return ''.join(['1' if k in text else '0' for k in keywords])

df['cooperations_num'] = df['cooperations'].apply(encode_cooperations)

df = df.drop('ostanparvane', axis=1)

df = df.drop('job_title', axis=1)

df.to_csv("files/lawyers_result.csv")
