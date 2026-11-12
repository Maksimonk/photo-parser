"""Окна согласия: cookie-баннеры и «этот сайт запрашивает согласие на использование ваших данных».

Два слоя (D-073):

1. **Правила** — работают всегда, и в профиле без torch. Сначала известные CMP по точным
   селекторам (Google Funding Choices, OneTrust, Didomi, Quantcast/InMobi, Sourcepoint,
   Cookiebot, Usercentrics, TrustArc, Complianz, Osano, Iubenda, CookieYes, Klaro, Axeptio,
   Borlabs, CookieScript, Termly и др.), затем — кнопка, чья надпись **целиком** — согласие
   на одном из 20+ языков, а среди её предков есть текст/класс про cookie / приватность /
   данные. Обходятся все фреймы и открытые shadow DOM. Баннер, который CMP дорисовывает
   с задержкой (Funding Choices грузится асинхронно), ловится повторными попытками: после
   загрузки — короткое ожидание с опросом, потом — на первых прокрутках и раз в несколько
   прокруток, пока на странице не нажато.
2. **Маленькая LLM** (``consent_llm.py``) — только если правила не нажали, а на странице
   видно перекрывающее окно про cookie/данные. Модель лишь выбирает одну из кнопок, которые
   код заранее разрешил (см. ``allowed_llm_buttons``); всё остальное решает код.

Чего не делаем никогда: возрастной барьер, вход/регистрация, подписка/оплата, формы с
паролем/e-mail/телефоном/картой — не трогаем ни правилами, ни моделью.
"""

from __future__ import annotations

import hashlib
import os
import re
import threading
import time
from typing import Any, Optional
from urllib.parse import urlparse

from .activity import log as activity_log
from .humanize.input_guard import click as guarded_click

# --- надписи кнопки согласия: строка целиком, после нормализации (нижний регистр, пробелы,
# кавычки/стрелки/точка по краям). Множество, а не регэксп: \b в JS не работает для
# кириллицы и CJK, а «OK» внутри «Book now» совпадать не должно.
_ACCEPT = {
    # английский
    "en": """accept | accept all | accept all cookies | accept cookies | accept & close | accept and close
        | accept & continue | accept and continue | accept all & close | accept all and close
        | accept all and continue | accept all & continue | accept and proceed | accept recommended
        | allow | allow all | allow all cookies | allow cookies | allow and continue | i accept | i agree
        | agree | agree all | agree to all | agree and close | agree & close | agree and continue
        | agree & continue | agree and proceed | i understand | understood | got it | ok | okay
        | ok, got it | ok got it | ok, i agree | ok, continue | yes, i agree | yes, i accept
        | consent | i consent | continue with consent | accept & proceed | that's ok | that's fine
        | sounds good | fine by me | accept cookies and continue""",
    # русский
    "ru": """принять | принять все | принять всё | принять все cookie | принять все файлы cookie
        | принять cookie | принять cookies | принять куки | принять файлы cookie | принять и закрыть
        | принять и продолжить | принять все и закрыть | принять всё и закрыть | разрешить
        | разрешить все | разрешить всё | разрешить cookie | разрешить куки | разрешить все cookie
        | согласен | согласна | соглашаюсь | я согласен | я согласна | я соглашаюсь | согласиться
        | согласиться и закрыть | согласен и продолжить | хорошо | понятно | ок | ok | ладно
        | принимаю | я принимаю | да, принимаю | да, я согласен | подтвердить согласие""",
    # украинский
    "uk": """прийняти | прийняти все | прийняти всі | прийняти всі cookie | дозволити | дозволити все
        | дозволити всі | погоджуюсь | погоджуюся | я погоджуюсь | згоден | згодна | добре | зрозуміло
        | приймаю""",
    # китайский (简体 / 繁體)
    "zh": """接受 | 全部接受 | 接受全部 | 接受所有 | 接受所有cookie | 接受所有 cookie | 接受cookie
        | 接受 cookie | 接受所有cookies | 同意 | 我同意 | 同意并继续 | 同意並繼續 | 同意并关闭 | 同意並關閉
        | 全部同意 | 同意全部 | 同意所有 | 允许 | 允许所有 | 允许全部 | 全部允许 | 允許 | 允許所有
        | 全部允許 | 接受並繼續 | 接受并继续 | 接受並關閉 | 接受并关闭 | 好的 | 知道了 | 我知道了
        | 确定 | 確定 | 确认 | 確認 | 我接受""",
    # японский
    "ja": """同意する | 同意します | すべて同意 | すべて同意する | 全て同意 | 全て同意する
        | すべて許可 | すべて許可する | 全て許可 | 許可する | 受け入れる | すべて受け入れる
        | すべてのcookieを受け入れる | 全てのcookieを受け入れる | すべてのクッキーを受け入れる
        | クッキーを受け入れる | 同意して閉じる | 同意して続ける | 承諾 | 承諾する | 了解 | 了解しました
        | ok | はい""",
    # корейский
    "ko": """동의 | 동의합니다 | 모두 동의 | 전체 동의 | 모두 수락 | 수락 | 수락합니다 | 모두 허용
        | 허용 | 쿠키 허용 | 확인 | 동의하고 계속""",
    # хинди
    "hi": """स्वीकार करें | सभी स्वीकार करें | स्वीकार | मैं सहमत हूँ | मैं सहमत हूं | सहमत | सहमत हूँ
        | सहमत हूं | अनुमति दें | सभी को अनुमति दें | ठीक है | सभी कुकीज़ स्वीकार करें
        | कुकीज़ स्वीकार करें""",
    # бенгальский
    "bn": """গ্রহণ করুন | সব গ্রহণ করুন | সবগুলো গ্রহণ করুন | আমি সম্মত | সম্মত | অনুমতি দিন
        | ঠিক আছে | সব কুকি গ্রহণ করুন""",
    # урду
    "ur": """قبول کریں | سب قبول کریں | میں متفق ہوں | متفق | اجازت دیں | ٹھیک ہے | منظور""",
    # арабский
    "ar": """قبول | قبول الكل | قبول الجميع | قبول جميع ملفات تعريف الارتباط | أقبل | اقبل | موافق
        | أوافق | اوافق | الموافقة | السماح | السماح للكل | السماح بالكل | حسنا | حسنًا | حسناً
        | فهمت | قبول ومتابعة | موافق ومتابعة""",
    # испанский
    "es": """aceptar | aceptar todo | aceptar todas | aceptar todos | aceptar cookies
        | aceptar todas las cookies | aceptar y cerrar | aceptar y continuar | acepto | estoy de acuerdo
        | de acuerdo | permitir | permitir todo | permitir todas | permitir cookies | entendido
        | vale | ok, entendido | consentir | consiento | aceptar todo y cerrar""",
    # португальский
    "pt": """aceitar | aceitar tudo | aceitar todos | aceitar todas | aceitar cookies
        | aceitar todos os cookies | aceito | concordo | eu concordo | permitir | permitir todos
        | permitir tudo | permitir cookies | entendi | ok, entendi | aceitar e fechar
        | aceitar e continuar | concordar | concordar e fechar | concordar e continuar""",
    # французский
    "fr": """accepter | tout accepter | accepter tout | accepter tous | accepter les cookies
        | accepter tous les cookies | accepter et fermer | accepter et continuer | j'accepte | j’accepte
        | je suis d'accord | je suis d’accord | d'accord | d’accord | autoriser | tout autoriser
        | autoriser tous | autoriser les cookies | compris | j'ai compris | j’ai compris
        | ok pour moi | accepter & fermer | consentir""",
    # немецкий
    "de": """akzeptieren | alle akzeptieren | alles akzeptieren | alle cookies akzeptieren
        | cookies akzeptieren | akzeptieren und schließen | akzeptieren & schließen
        | akzeptieren und weiter | alle akzeptieren und weiter | zustimmen | allen zustimmen
        | alle zustimmen | zustimmen und weiter | zustimmen & weiter | zustimmen und schließen
        | ich stimme zu | einverstanden | ich bin einverstanden | erlauben | alle erlauben
        | alle cookies erlauben | annehmen | alle annehmen | verstanden | ok, verstanden
        | akzeptieren und fortfahren | zulassen | alle zulassen | alle cookies zulassen""",
    # итальянский
    "it": """accetta | accetta tutto | accetta tutti | accetta i cookie | accetta tutti i cookie
        | accetto | acconsento | sono d'accordo | sono d’accordo | d'accordo | d’accordo | consenti
        | consenti tutti | consenti tutto | permetti | ho capito | accetta e chiudi
        | accetta e continua""",
    # турецкий
    "tr": """kabul et | kabul ediyorum | tümünü kabul et | hepsini kabul et | tüm çerezleri kabul et
        | çerezleri kabul et | onayla | onaylıyorum | izin ver | tümüne izin ver | anladım | tamam
        | kabul et ve kapat | kabul et ve devam et""",
    # польский
    "pl": """akceptuj | akceptuję | akceptuj wszystko | akceptuj wszystkie | zaakceptuj
        | zaakceptuj wszystko | zaakceptuj wszystkie | akceptuję wszystkie | zgadzam się
        | zgoda | wyrażam zgodę | zezwól | zezwól na wszystkie | pozwól | rozumiem | ok, rozumiem
        | przejdź do serwisu | akceptuj i zamknij | akceptuję i przechodzę do serwisu""",
    # вьетнамский
    "vi": """chấp nhận | chấp nhận tất cả | đồng ý | tôi đồng ý | đồng ý tất cả | cho phép
        | cho phép tất cả | đã hiểu | tôi hiểu | đồng ý và đóng | chấp nhận và đóng""",
    # индонезийский / малайский
    "id": """terima | terima semua | terima semua cookie | setuju | saya setuju | izinkan
        | izinkan semua | mengerti | saya mengerti | oke | baik | terima dan tutup | terima dan lanjutkan""",
    # нидерландский / скандинавские — частые CMP в ЕС
    "misc": """accepteren | alles accepteren | alle cookies accepteren | akkoord | ik ga akkoord
        | toestaan | alles toestaan | acceptera | acceptera alla | godkänn | godkänn alla | tillåt alla
        | accepter alle | godta | godta alle | hyväksy | hyväksy kaikki | přijmout vše | souhlasím
        | elfogadom | összes elfogadása | acceptă | accept tot | sunt de acord | αποδοχή | αποδοχή όλων
        | συμφωνώ | prihvati sve | sprejmi vse | prijať všetko | קבל | אישור | אני מסכים | ยอมรับ
        | ยอมรับทั้งหมด | ตกลง""",
}


def _phrases(text: str) -> list[str]:
    return [p.strip() for p in text.replace("\n", " ").split("|") if p.strip()]


ACCEPT_LABELS: frozenset[str] = frozenset(
    p.lower() for block in _ACCEPT.values() for p in _phrases(block)
)

# Контекст баннера согласия: подстрока в тексте/классе/id одного из предков кнопки (или во всём
# окне — для LLM-слоя). Только «про cookie/приватность/данные», без голого «согласен/同意»:
# кнопка «Согласен» в окне правил сервиса — юридическое заявление, а не cookie.
CONSENT_CONTEXT_PATTERN = (
    r"cookie|cookies|куки|кукі|consent|gdpr|rgpd|dsgvo|lgpd|\btcf\b|\bcmp\b|privacy|"
    r"personal data|your data|partners|vendors|"
    r"конфиденциальн|персональн|ваших данных|ваши данные|использование данных|обработк[уиа] данных|"
    r"согласие на|партн[её]р|файл[аыов]* cookie|"
    r"конфіденційн|персональних даних|ваших даних|"
    r"datenschutz|einwilligung|ihre daten|partner|"
    r"consentimiento|privacidad|datos personales|tus datos|sus datos|"
    r"confidentialité|vos données|données personnelles|consentement|"
    r"consenso|dati personali|i tuoi dati|riservatezza|"
    r"privacidade|consentimento|dados pessoais|seus dados|"
    r"gizlilik|çerez|kişisel veri|"
    r"prywatno|ciasteczk|dane osobowe|twoich danych|zgod[ayę] na|"
    r"quyền riêng tư|dữ liệu cá nhân|"
    r"privasi|data pribadi|persetujuan|"
    r"隐私|隱私|个人信息|個人資料|个人数据|個人數據|"
    r"クッキー|プライバシー|個人情報|"
    r"쿠키|개인정보|"
    r"कुकी|कुकीज़|गोपनीयता|व्यक्तिगत डेटा|"
    r"ملفات تعريف الارتباط|الكوكيز|ملفات الكوكيز|الخصوصية|بياناتك|البيانات الشخصية|"
    r"কুকি|গোপনীয়তা|ব্যক্তিগত তথ্য|"
    r"کوکیز|کوکی|رازداری|ذاتی ڈیٹا"
)

# Возрастной барьер: подтверждать возраст за человека нельзя никогда (ни правилами, ни моделью).
AGE_GATE_PATTERN = (
    r"(18|21)\s*\+|(18|21)\s*(лет|года|years|or\s+older|ans|años|anos|jahre|anni|yaş|lat)|исполнилось|"
    r"старше\s+18|age\s+verification|verify\s+your\s+age|are\s+you\s+(over|of\s+legal)|legal\s+age|"
    r"adults?\s+only|altersverifikation|vérification de l'âge|verificación de edad|"
    r"(18|21)\s*歳|(18|21)\s*岁|(18|21)\s*歲|满\s*18|滿\s*18|成年|(18|21)\s*세|성인|"
    r"(18|21)\s*साल|(18|21)\s*عام|(18|21)\s*سنة"
)

# Окно — вход/регистрация, подписка/оплата: модель не зовём вовсе (правила тоже не жмут —
# у них надпись должна быть согласием, а форма с паролем/e-mail/телефоном пропускается).
LLM_FORBIDDEN_TEXT = (
    r"log\s*in|sign\s*in|sign\s*up|create (an )?account|password|войти|войдите|вход в|регистрац|пароль|"
    r"anmelden|registrieren|passwort|connexion|mot de passe|iniciar sesión|contraseña|"
    r"newsletter|рассылк|subscribe now|оформить подписку|подпишитесь|abonnieren|abonnez|suscríbete|"
    r"payment|оплат|credit card|кредитн|bezahlen|paiement|pago|"
    r"登录|登入|注册|註冊|密码|密碼|订阅|訂閱|支付|付款|ログイン|パスワード|購入|로그인|비밀번호|결제|"
    r"लॉग इन|पासवर्ड|تسجيل الدخول|كلمة المرور|اشتراك"
)

# Надпись кнопки, которую модель не получит ни при каком тексте окна (подстрока, без учёта регистра):
# отказ, «только необходимые», настройки/подробнее/политика, вход, покупка, подписка, удаление.
_LLM_FORBIDDEN_LABEL = (
    # отказ и «только необходимые»
    r"reject|decline|deny|refuse|disagree|do not|don't|dont |without|only necessary|necessary only|"
    r"essential only|only essential|required only|only required|"
    r"отклон|отказ|не соглас|не принима|без согласия|без принятия|только необходим|только обязательн|"
    r"только технич|відхил|відмов|лише необхідн|"
    r"ablehnen|nur notwendig|nur erforderlich|nur essenziell|ohne|"
    r"refuser|rejeter|continuer sans|uniquement|tout refuser|"
    r"rechazar|solo necesari|sólo necesari|sin aceptar|continuar sin|"
    r"rifiut|solo necessari|continua senza|"
    r"rejeitar|recusar|apenas necess|continuar sem|"
    r"reddet|yalnızca gerekli|sadece gerekli|"
    r"odrzu|tylko niezbędne|tylko niezbedne|"
    r"từ chối|chỉ cần thiết|"
    r"tolak|hanya yang diperlukan|"
    r"拒绝|拒絕|不同意|不接受|仅必要|僅必要|仅限必要|拒否|同意しない|必要なもののみ|거부|거절|동의 안|"
    r"अस्वीकार|केवल आवश्यक|رفض|الضرورية فقط|প্রত্যাখ্যান|مسترد|"
    # настройки, подробнее, политика, партнёры
    r"setting|customi|manage|preference|options|more info|learn more|details|policy|partners|vendors|"
    r"purposes|настро|параметр|подробн|политик|партн|управл|узнать больше|"
    r"налаштув|детальн|"
    r"einstellung|anpassen|verwalten|mehr erfahren|mehr infos|details|datenschutzerkl|impressum|"
    r"paramètre|personnaliser|gérer|en savoir|politique|"
    r"configur|personaliz|gestionar|más información|mas informacion|política|"
    r"impostazioni|personalizza|gestisci|ulteriori|maggiori|"
    r"definições|gerir|gerenciar|saiba mais|"
    r"ayarlar|özelleştir|yönet|daha fazla|"
    r"ustawienia|dostosuj|zarządzaj|więcej|"
    r"cài đặt|tùy chỉnh|quản lý|tìm hiểu|"
    r"pengaturan|kelola|selengkapnya|"
    r"设置|設定|设定|管理|自定义|自訂|详情|詳情|詳細|了解更多|隐私政策|隱私權政策|政策|"
    r"설정|관리|자세히|정책|सेटिंग|प्रबंधित|अधिक जानें|नीति|"
    r"الإعدادات|إعدادات|إدارة|المزيد|سياسة|সেটিংস|নীতি|ترتیبات|پالیسی|"
    # вход, регистрация, подписка, покупка, оплата, удаление, возраст
    r"log in|login|sign in|sign up|signup|register|create account|subscribe|unsubscribe|buy|purchase|"
    r"\bpay\b|pay now|checkout|order|donate|delete|remove|"
    r"войти|вход|регистр|зарегистр|подпис|купить|оплат|заказ|удалить|пожертв|"
    r"увійти|підпис|купити|видалити|"
    r"anmelden|registrieren|abonnieren|kaufen|bezahlen|löschen|bestellen|"
    r"connexion|s'inscrire|abonner|acheter|payer|supprimer|commander|"
    r"iniciar sesión|registr|suscrib|comprar|pagar|eliminar|"
    r"accedi|iscriviti|abbonati|acquista|paga |elimina|"
    r"entrar|assinar|excluir|"
    r"giriş|kayıt|abone|satın|ödeme|sil$|"
    r"zaloguj|zarejestruj|subskrybuj|kup |zapłać|usuń|"
    r"đăng nhập|đăng ký|mua |thanh toán|xóa|"
    r"masuk|daftar|berlangganan|beli|bayar|hapus|"
    r"登录|登入|注册|註冊|订阅|訂閱|购买|購買|支付|付款|删除|刪除|ログイン|登録|購読|購入|支払|削除|"
    r"로그인|가입|구독|구매|결제|삭제|लॉग इन|साइन अप|सदस्यता|खरीद|भुगतान|हटाएं|"
    r"تسجيل|اشترك|اشتراك|شراء|دفع|حذف|লগ ইন|সাবস্ক্রাইব|কিনুন|لاگ ان|سبسکرائب|خریدیں|"
    r"\b18\b|\b21\b|years old|лет|\bage\b|возраст|i am over|мне есть"
)
LLM_FORBIDDEN_LABEL_RE = re.compile(_LLM_FORBIDDEN_LABEL, re.I)
# Только крестик/«Закрыть» целиком — не согласие (а «Принять и закрыть» — согласие, его ловят правила).
_CLOSE_ONLY_RE = re.compile(
    r"^(×|✕|✖|x|close|закрыть|закрити|dismiss|schließen|fermer|cerrar|chiudi|fechar|kapat|zamknij|"
    r"đóng|tutup|关闭|關閉|閉じる|닫기|बंद करें|إغلاق|বন্ধ|بند کریں|not now|не сейчас|later|позже|"
    r"skip|пропустить|no thanks|нет, спасибо)$",
    re.I,
)

# Известные CMP: точный селектор кнопки «принять всё» (по документации/исходникам CMP и правилам
# DuckDuckGo autoconsent, проверено 2026-11). Ищутся во всех фреймах и открытых shadow DOM.
CMP_SELECTORS: tuple[tuple[str, str], ...] = (
    ("funding-choices", ".fc-consent-root .fc-cta-consent, button.fc-button.fc-cta-consent"),
    ("onetrust", "#onetrust-accept-btn-handler, #accept-recommended-btn-handler, .js-accept-cookies"),
    ("didomi", "#didomi-notice-agree-button"),
    ("quantcast", '.qc-cmp2-summary-buttons button[mode="primary"], #qc-cmp2-ui button[mode="primary"]'),
    ("sourcepoint", "button.sp_choice_type_11, button.sp_choice_type_ACCEPT_ALL"),
    ("cookiebot", "#CybotCookiebotDialogBodyLevelButtonLevelOptinAllowAll, #CybotCookiebotDialogBodyButtonAccept, "
                  "#CybotCookiebotDialogBodyLevelButtonAccept"),
    ("usercentrics", 'button[data-testid="uc-accept-all-button"], #usercentrics-cmp-ui button#accept, '
                     "button.uc-accept-button"),
    ("trustarc", "#truste-consent-button, .trustarc-agree-btn"),
    ("complianz", ".cmplz-cookiebanner .cmplz-accept, .cmplz-btn.cmplz-accept"),
    ("osano", ".osano-cm-accept-all, .osano-cm-dialog .osano-cm-accept"),
    ("iubenda", ".iubenda-cs-accept-btn"),
    ("cookieyes", ".cky-consent-container [data-cky-tag=accept-button], .cky-btn-accept"),
    ("klaro", ".klaro .cm-btn-accept-all, .klaro .cookie-notice .cm-btn-success"),
    ("axeptio", "button#axeptio_btn_acceptAll"),
    ("borlabs", "a[data-cookie-accept-all], .brlbs-btn-accept-all"),
    ("cookiescript", "#cookiescript_accept"),
    ("termly", '[data-tid="banner-accept"]'),
    ("cookie-law-info", '[data-cli_action="accept"], #wt-cli-accept-all-btn, #cookie_action_close_header'),
    ("cookiefirst", "button[data-cookiefirst-action=accept]"),
    ("civic", "#ccc-notify-accept, #ccc-recommended-settings"),
    ("cookieconsent", ".cm__btn[data-role=all], #s-all-bn"),
    ("cookiehub", ".ch2-allow-all-btn"),
    ("consentmanager", ".cmpboxbtnyes"),
    ("evidon", "#_evidon-accept-button, #_evidon-banner-acceptbutton"),
    ("moove", ".moove-gdpr-infobar-allow-all"),
    ("hubspot", "#hs-eu-confirmation-button"),
    ("ezoic", "#ez-accept-all"),
    ("fides", "#fides-banner .fides-accept-all-button"),
    ("piwik-pro", "#PiwikPROConsentForm-agree-to-all, #ppms_cm_agree-to-all"),
    ("shopify", "#shopify-pc__banner__btn-accept"),
    ("ccm19", "#ccm-widget .ccm--save-settings[data-full-consent='true']"),
    ("clickio", '#cl-consent [data-role="b_agree"]'),
    ("google-consent", 'form[action^="https://consent.google."][action$="/save"]:has(input[name=set_eom][value=false]) button, '
                       'form[action^="https://consent.youtube."][action$="/save"]:has(input[name=set_eom][value=false]) button'),
    ("meta", "button[data-testid='cookie-policy-manage-dialog-accept-button'], "
             "button[data-cookiebanner='accept_button']"),
    ("generic", ".cookie-accept, .cookies-accept, .accept-cookies, #cookie-accept, #accept-cookies"),
)

# Признаки CMP, который ещё дорисует окно: стоит подождать его подольше.
_CMP_SIGNALS_JS = r"""() => {
  const w = window;
  if (w.googlefc || w.__tcfapi || w.__cmp || w.__uspapi || w.__gpp || w.Didomi || w.OneTrust
      || w.Optanon || w.Cookiebot || w.UC_UI || w.__ucCmp || w._sp_ || w._sp_queue || w.truste
      || w.__cmpGdprAppliesGlobally) return true;
  return !!document.querySelector(
    'script[src*="fundingchoicesmessages"], iframe[name="googlefcPresent"], iframe[name="__tcfapiLocator"], '
    + 'script[src*="cookielaw.org"], script[src*="onetrust"], script[src*="didomi"], script[src*="quantcast"], '
    + 'script[src*="sourcepoint"], script[src*="cookiebot"], script[src*="usercentrics"], '
    + 'script[src*="consentmanager"], script[src*="trustarc"], script[src*="iubenda"], script[src*="cookieyes"]');
}"""

# Общие функции JS: обход shadow DOM, видимость, нормализация надписи.
_JS_LIB = r"""
  const vis = (el) => {
    if (!el || !el.getBoundingClientRect) return false;
    const r = el.getBoundingClientRect();
    const s = getComputedStyle(el);
    return r.width > 4 && r.height > 4 && s.visibility !== 'hidden' && s.display !== 'none'
      && Number(s.opacity) > 0.05;
  };
  const roots = [document];
  const collect = (root) => {
    for (const el of root.querySelectorAll('*')) {
      if (el.shadowRoot) { roots.push(el.shadowRoot); collect(el.shadowRoot); }
    }
  };
  collect(document);
  const up = (n) => {
    if (n.parentElement) return n.parentElement;
    const r = n.getRootNode && n.getRootNode();
    return r && r.host ? r.host : null;
  };
  const norm = (s) => (s || '').replace(/\s+/g, ' ').trim().toLowerCase()
    .replace(/^[\s"'«»„“”‚‘’‹›→←✓✔>\-–—•]+/u, '')
    .replace(/[\s"'«»„“”‚‘’‹›→←✓✔>.!。！:：\-–—•]+$/u, '');
  const labelOf = (b) => ((b.innerText || b.value || b.getAttribute('aria-label') || b.getAttribute('title') || '') + '')
    .replace(/\s+/g, ' ').trim();
  // innerText не видит содержимое shadow root вложенных элементов — добираем его сами
  const deepText = (node, budget = 4) => {
    let t = node.innerText || '';
    if (budget <= 0 || !node.querySelectorAll) return t;
    const scopes = node.shadowRoot ? [node, node.shadowRoot] : [node];
    for (const sc of scopes) {
      if (sc !== node) for (const c of sc.children) t += ' ' + deepText(c, budget - 1);
      for (const el of sc.querySelectorAll('*')) {
        if (el.shadowRoot) for (const c of el.shadowRoot.children) t += ' ' + deepText(c, budget - 1);
        if (t.length > 4000) return t;
      }
    }
    return t;
  };
  const isTop = window === window.top;
  const BTN = 'button, [role="button"], a, input[type="button"], input[type="submit"]';
  const riskyForm = (b) => {
    const form = b.closest && b.closest('form');
    return !!(form && form.querySelector('input[type="password"], input[type="email"], input[type="tel"], '
      + 'input[autocomplete^="cc-"]'));
  };
"""

_MARK_CONSENT_JS = r"""(args) => {
""" + _JS_LIB + r"""
  const accept = new Set(args.accept);
  const context = new RegExp(args.context, 'iu');
  const age = new RegExp(args.age, 'iu');
  const reject = new RegExp(args.reject, 'iu');
  for (const root of roots) root.querySelectorAll('[data-parser-consent]').forEach((el) => el.removeAttribute('data-parser-consent'));
  // возрастной барьер среди предков — не трогаем ничего внутри
  const ageGate = (el) => {
    for (let node = up(el), d = 0; node && d < 10; node = up(node), d++) {
      if (node === document.documentElement || (node === document.body && isTop)) break;
      const t = deepText(node);
      if (t.length <= 3000 && age.test(t)) return true;
    }
    return false;
  };
  const RISKY_INPUT = 'input[type="password"], input[type="email"], input[type="tel"], input[autocomplete^="cc-"]';
  // ближайший предок «про cookie/данные» (или null); окно с полями пароля/e-mail/телефона/карты —
  // это вход или подписка, а не согласие: такое окно не трогаем
  const inConsent = (el) => {
    let node = up(el);
    for (let depth = 0; node && depth < 10; depth++, node = up(node)) {
      // body/html главной страницы содержат весь текст, включая сам баннер, — не контекст;
      // во фрейме CMP (Sourcepoint, TrustArc) body — это и есть баннер
      if (node === document.documentElement) break;
      if (node === document.body && isTop) break;
      const marks = (node.id || '') + ' ' + (typeof node.className === 'string' ? node.className : '')
        + ' ' + (node.getAttribute ? (node.getAttribute('aria-label') || '') : '');
      const text = deepText(node);
      if (context.test(marks) || (text.length <= 3000 && context.test(text))) {
        return node.querySelector && node.querySelector(RISKY_INPUT) ? null : node;
      }
    }
    if (!isTop && context.test((document.title || '') + ' ' + location.href)) {
      return document.querySelector(RISKY_INPUT) ? null : document.body;
    }
    return null;
  };
  const mark = (b, how, label) => {
    b.setAttribute('data-parser-consent', '1');
    return { how, label: label || labelOf(b) };
  };
  // 1) известные CMP — точный селектор
  for (const [name, sel] of args.selectors) {
    for (const root of roots) {
      let found;
      try { found = root.querySelectorAll(sel); } catch (e) { continue; }
      for (const b of found) {
        if (!vis(b) || riskyForm(b) || ageGate(b)) continue;
        const label = labelOf(b);
        if (label && reject.test(label)) continue;  // перестраховка: селектор не должен вести к отказу
        return mark(b, 'cmp:' + name, label);
      }
    }
  }
  // 2) надпись согласия целиком + контекст cookie/данных у предков
  for (const root of roots) {
    for (const b of root.querySelectorAll(BTN)) {
      if (!vis(b)) continue;
      const label = labelOf(b);
      if (!label || label.length > 60 || !accept.has(norm(label))) continue;
      if (riskyForm(b) || ageGate(b) || !inConsent(b)) continue;
      return mark(b, 'text', label);
    }
  }
  return null;
}"""

# Перекрывающее окно для LLM-слоя: fixed/sticky/dialog/aria-modal/большой z-index, заметная доля
# экрана, текст про cookie/данные; его видимые кнопки размечаются data-parser-cbtn=<номер>.
_OVERLAY_JS = r"""(args) => {
""" + _JS_LIB + r"""
  const context = new RegExp(args.context, 'iu');
  for (const root of roots) root.querySelectorAll('[data-parser-cbtn]').forEach((el) => el.removeAttribute('data-parser-cbtn'));
  const vw = window.innerWidth || 1, vh = window.innerHeight || 1;
  const overlayLike = (el) => {
    const s = getComputedStyle(el);
    const z = parseInt(s.zIndex, 10);
    return s.position === 'fixed' || s.position === 'sticky'
      || el.getAttribute('role') === 'dialog' || el.getAttribute('role') === 'alertdialog'
      || el.getAttribute('aria-modal') === 'true' || el.tagName === 'DIALOG'
      || (s.position !== 'static' && z >= 1000);
  };
  const buttonsIn = (box) => {
    const out = [];
    const scan = (root) => {
      for (const b of root.querySelectorAll(BTN)) {
        if (!vis(b) || out.includes(b)) continue;
        out.push(b);
      }
      for (const el of root.querySelectorAll('*')) if (el.shadowRoot) scan(el.shadowRoot);
    };
    scan(box);
    if (box.shadowRoot) scan(box.shadowRoot);
    return out;
  };
  const cands = [];
  if (!isTop) {
    if (document.body && vw * vh >= 200 * 80) cands.push(document.body);
  } else {
    for (const root of roots) {
      for (const el of root.querySelectorAll('div, section, aside, dialog, form, [role], footer, header')) {
        if (!overlayLike(el) || !vis(el)) continue;
        const r = el.getBoundingClientRect();
        const w = Math.min(r.right, vw) - Math.max(r.left, 0), h = Math.min(r.bottom, vh) - Math.max(r.top, 0);
        if (w <= 0 || h <= 0) continue;
        const share = (w * h) / (vw * vh);
        if (share < 0.04 && !(w >= vw * 0.5 && h >= 40)) continue;
        cands.push(el);
      }
    }
  }
  let best = null;
  for (const el of cands) {
    const text = deepText(el).replace(/\s+/g, ' ').trim();
    if (!text || !context.test(text)) continue;
    // просмотрщик галереи (крупные фото внутри) — не окно согласия
    const viewer = [...el.querySelectorAll('img, video')].some((m) => {
      const r = m.getBoundingClientRect();
      return r.width > 300 && r.height > 300;
    });
    if (viewer) continue;
    const btns = buttonsIn(el);
    if (!btns.length) continue;
    const r = el.getBoundingClientRect();
    const area = r.width * r.height;
    // самый тесный контейнер с текстом и кнопками (диалог внутри полноэкранной подложки)
    if (!best || area < best.area) best = { el, text, btns, area };
  }
  if (!best) return null;
  const box = best.el;
  const q = (sel) => !!box.querySelector(sel);
  const inputs = {
    password: q('input[type="password"]'),
    email: q('input[type="email"], input[name*="mail" i], input[autocomplete="email"]'),
    tel: q('input[type="tel"], input[autocomplete="tel"]'),
    card: q('input[autocomplete^="cc-"], input[name*="card" i], input[name*="cvv" i], input[name*="cvc" i]'),
    text: q('input[type="text"], input:not([type]), textarea'),
  };
  const buttons = [];
  for (const b of best.btns) {
    const label = labelOf(b);
    if (!label || label.length > 80) continue;
    if (buttons.some((x) => x.label === label)) continue;
    const href = b.tagName === 'A' ? (b.getAttribute('href') || '') : '';
    // ссылка, уводящая на другую страницу, — не кнопка окна
    const nav = !!href && !/^(#|javascript:)/i.test(href.trim());
    const i = buttons.length + 1;
    b.setAttribute('data-parser-cbtn', String(i));
    buttons.push({ i, label, nav, form: riskyForm(b) });
    if (buttons.length >= 12) break;
  }
  const r = box.getBoundingClientRect();
  return {
    text: best.text.slice(0, args.maxText || 2000), buttons, inputs,
    share: Math.round(1000 * r.width * r.height / (vw * vh)) / 1000,
    frame: !isTop, tag: box.tagName.toLowerCase(), id: box.id || '',
    cls: (typeof box.className === 'string' ? box.className : '').slice(0, 80),
  };
}"""

_REJECT_FOR_CMP = (
    r"reject|decline|deny|refuse|only necessary|necessary only|отклон|отказ|только необходим|ablehnen|"
    r"refuser|rechazar|rifiut|rejeitar|reddet|odrzu|拒绝|拒絕|拒否|거부|رفض|без согласия|without|ohne|sans|sin "
)

CONSENT_FLAG_JS = "() => window.__photoParserConsent || ''"
_SET_FLAG_JS = "(v) => { window.__photoParserConsent = v; }"

# Ожидание баннера после загрузки: CMP есть на странице — дольше; первый визит домена — коротко.
WAIT_CMP_MS = 4000
WAIT_FIRST_VISIT_MS = 1500
POLL_MS = 300
MAX_CLICKS_PER_DOCUMENT = 3

_lock = threading.Lock()
# хост → "accepted" | "seen" (в памяти процесса): повторный визит домена не ждёт баннер без признаков CMP
_DOMAINS: dict[str, str] = {}


def _host(url: str) -> str:
    try:
        return (urlparse(url).hostname or "").lower().removeprefix("www.")
    except ValueError:
        return ""


def normalize_label(label: str) -> str:
    """Как ``norm`` в JS: нижний регистр, пробелы, кавычки/стрелки/точка по краям."""
    text = re.sub(r"\s+", " ", label or "").strip().lower()
    text = re.sub(r"^[\s\"'«»„“”‚‘’‹›→←✓✔>\-–—•]+", "", text)
    return re.sub(r"[\s\"'«»„“”‚‘’‹›→←✓✔>.!。！:：\-–—•]+$", "", text)


def is_cookie_accept_label(label: str) -> bool:
    """Надпись кнопки согласия целиком (а не «OK» внутри «Book now» и т.п.)."""
    return normalize_label(label) in ACCEPT_LABELS


def looks_like_consent_text(text: str) -> bool:
    return bool(text and re.search(CONSENT_CONTEXT_PATTERN, text, re.I))


def looks_like_age_gate(text: str) -> bool:
    return bool(text and re.search(AGE_GATE_PATTERN, text, re.I))


def llm_label_allowed(label: str) -> bool:
    """Кнопка, которую можно показать модели: не отказ/настройки/вход/покупка/крестик."""
    text = (label or "").strip()
    if not text or len(text) > 60:
        return False
    if _CLOSE_ONLY_RE.match(normalize_label(text)):
        return False
    return not LLM_FORBIDDEN_LABEL_RE.search(text)


def overlay_block_reason(overlay: dict[str, Any]) -> Optional[str]:
    """Почему окну нельзя доверить выбор кнопки (None — можно). Проверяет код, не модель."""
    inputs = overlay.get("inputs") or {}
    for kind in ("password", "email", "tel", "card"):
        if inputs.get(kind):
            return f"input:{kind}"
    text = overlay.get("text") or ""
    if looks_like_age_gate(text):
        return "age_gate"
    if re.search(LLM_FORBIDDEN_TEXT, text, re.I):
        return "auth_or_payment"
    if not looks_like_consent_text(text):
        return "not_consent"
    return None


def allowed_llm_buttons(overlay: dict[str, Any]) -> list[dict[str, Any]]:
    return [b for b in overlay.get("buttons") or []
            if not b.get("nav") and not b.get("form") and llm_label_allowed(str(b.get("label") or ""))]


def overlay_fingerprint(overlay: dict[str, Any]) -> str:
    """Отпечаток окна: начало текста + надписи кнопок (цифры выкинуты — счётчики партнёров)."""
    text = re.sub(r"\d+", "#", normalize_label(overlay.get("text") or ""))[:400]
    labels = "|".join(normalize_label(str(b.get("label") or "")) for b in overlay.get("buttons") or [])
    return hashlib.sha1(f"{text}\n{labels}".encode("utf-8")).hexdigest()[:16]


def _frames(page) -> list:
    frames = [page]
    try:
        frames.extend(f for f in page.frames if f is not page.main_frame)
    except Exception:  # noqa: BLE001
        pass
    return frames


def _frame_visible(page, frame) -> bool:
    """Фрейм на экране и не крошечный (пиксели рекламы и счётчиков пропускаем)."""
    if frame is page:
        return True
    try:
        if frame.is_detached():
            return False
        box = frame.frame_element().bounding_box()
    except Exception:  # noqa: BLE001 — фрейм уже отцепился
        return False
    return bool(box and box.get("width", 0) >= 150 and box.get("height", 0) >= 40)


def _page_flag(page) -> str:
    try:
        return str(page.evaluate(CONSENT_FLAG_JS) or "")
    except Exception:  # noqa: BLE001
        return ""


def _set_flag(page, value: str) -> None:
    try:
        page.evaluate(_SET_FLAG_JS, value)
    except Exception:  # noqa: BLE001
        pass


def _clicks_so_far(page) -> int:
    try:
        return int(page.evaluate("() => window.__photoParserConsentClicks || 0") or 0)
    except Exception:  # noqa: BLE001
        return 0


def _count_click(page) -> None:
    try:
        page.evaluate("() => { window.__photoParserConsentClicks = (window.__photoParserConsentClicks || 0) + 1; }")
    except Exception:  # noqa: BLE001
        pass


def _click_marked(page, frame, selector: str) -> bool:
    """Клик по размеченной кнопке; перекрыта/анимируется — JS-клик. True — кнопка ушла."""
    loc = frame.locator(selector).first
    try:
        guarded_click(loc, timeout=1500)
    except Exception:  # noqa: BLE001 — перекрыта подложкой, ещё анимируется
        try:
            loc.evaluate("(el) => el.click()")
        except Exception:  # noqa: BLE001
            return False
    _count_click(page)
    try:
        page.wait_for_timeout(500)
    except Exception:  # noqa: BLE001
        pass
    try:
        return not loc.is_visible()
    except Exception:  # noqa: BLE001 — элемент/фрейм исчез вместе с баннером
        return True


def _rules_once(page) -> Optional[dict[str, Any]]:
    args = {
        "accept": sorted(ACCEPT_LABELS),
        "context": CONSENT_CONTEXT_PATTERN,
        "age": AGE_GATE_PATTERN,
        "reject": _REJECT_FOR_CMP,
        "selectors": [list(item) for item in CMP_SELECTORS],
    }
    for frame in _frames(page):
        if not _frame_visible(page, frame):
            continue
        try:
            hit = frame.evaluate(_MARK_CONSENT_JS, args)
        except Exception:  # noqa: BLE001 — фрейм уничтожен / навигация
            continue
        if not hit:
            continue
        gone = _click_marked(page, frame, '[data-parser-consent="1"]')
        hit["gone"] = gone
        hit["frame"] = frame is not page
        return hit
    return None


def _cmp_pending(page) -> bool:
    try:
        return bool(page.evaluate(_CMP_SIGNALS_JS))
    except Exception:  # noqa: BLE001
        return False


def find_overlay(page) -> Optional[tuple[Any, dict[str, Any]]]:
    """Перекрывающее окно про cookie/данные (главная страница или видимый фрейм CMP)."""
    args = {"context": CONSENT_CONTEXT_PATTERN, "maxText": 2000}
    for frame in _frames(page):
        if not _frame_visible(page, frame):
            continue
        try:
            found = frame.evaluate(_OVERLAY_JS, args)
        except Exception:  # noqa: BLE001
            continue
        if found:
            return frame, found
    return None


def accept_consent(page, *, wait_ms: Optional[int] = None, use_llm: bool = True) -> Optional[str]:
    """Нажать согласие в окне cookie/данных. Возвращает надпись нажатой кнопки или None.

    ``wait_ms`` — сколько ждать появления баннера (опрос каждые 300 мс); None — само:
    есть признаки CMP (``__tcfapi``, ``googlefc``, скрипт Funding Choices/OneTrust/…) — 4 с,
    первый визит домена в этом процессе — 1,5 с, иначе — одна проверка. Уже нажатое на
    этом документе (флаг в окне страницы) повторно не трогаем. Если правила не нашли кнопку,
    а окно про cookie/данные перекрывает экран, — маленькая LLM (``consent_llm``), один раз
    на домен и отпечаток окна.
    """
    try:
        url = page.url
    except Exception:  # noqa: BLE001
        return None
    if use_llm:
        from . import consent_llm

        consent_llm.release_if_idle()
    if _page_flag(page) == "done" or _clicks_so_far(page) >= MAX_CLICKS_PER_DOCUMENT:
        return None
    host = _host(url)
    if wait_ms is None:
        if _cmp_pending(page):
            wait_ms = WAIT_CMP_MS
        else:
            with _lock:
                first = host not in _DOMAINS
            wait_ms = WAIT_FIRST_VISIT_MS if first else 0
    with _lock:
        _DOMAINS.setdefault(host, "seen")
    deadline = time.monotonic() + max(0, wait_ms) / 1000.0
    while True:
        hit = _rules_once(page)
        if hit:
            label = str(hit.get("label") or hit.get("how"))
            how = str(hit.get("how"))
            print(f"[*] Согласие: нажал «{label}» ({how}{', во фрейме' if hit.get('frame') else ''})")
            activity_log("cookies", url, f"label={label} how={how} frame={int(bool(hit.get('frame')))} "
                         f"gone={int(bool(hit.get('gone')))}", level="ok")
            if hit.get("gone"):
                _set_flag(page, "done")
            with _lock:
                _DOMAINS[host] = "accepted"
            return label
        if time.monotonic() >= deadline:
            break
        try:
            page.wait_for_timeout(POLL_MS)
        except Exception:  # noqa: BLE001 — страница закрыта
            return None
    if not use_llm:
        return None
    from . import consent_llm

    label = consent_llm.try_overlay(page, host=host, url=url)
    if label:
        _set_flag(page, "done")
        with _lock:
            _DOMAINS[host] = "accepted"
    return label


def reset_memory() -> None:
    """Забыть домены (тесты)."""
    with _lock:
        _DOMAINS.clear()


def env_flag(name: str) -> Optional[bool]:
    raw = (os.environ.get(name) or "").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    return None
