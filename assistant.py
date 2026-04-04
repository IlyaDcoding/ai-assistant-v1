import os
from langchain_ollama import ChatOllama
import whisper
import torch
import logging
import transformers
from dotenv import load_dotenv
from faster_whisper import WhisperModel
from operator import itemgetter

from telegram import Update, ReplyKeyboardMarkup
from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes

# Базовые компоненты для сборки цепочек (LCEL)
#from langchain_huggingface import HuggingFaceEndpoint, HuggingFaceEmbeddings
from langchain_ollama import OllamaEmbeddings
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
#from langchain_huggingface import ChatHuggingFace

load_dotenv() # Загружает токены из .env

# Выключаем предупреждения pypdf, чтобы видеть только важное
logging.getLogger("pypdf").setLevel(logging.ERROR)

# 1. Отключаем логи трансформеров и предсказаний
transformers.utils.logging.set_verbosity_error()
logging.getLogger("sentence_transformers").setLevel(logging.ERROR)
logging.getLogger("pypdf").setLevel(logging.ERROR)

# 2. Подавляем системные уведомления TensorFlow/других бэкендов (по желанию)
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"



# --- 1. НАСТРОЙКИ ---
#HF_TOKEN = os.getenv("HF_TOKEN")
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")

# --- 2. ПОДГОТОВКА RAG (Внешние данные) ---
# Эмбеддинги нужны в любом случае (и для поиска в готовой базе, и для создания новой)
embeddings = OllamaEmbeddings(
    model="mxbai-embed-large"
)
INDEX_PATH = "faiss_index"

if os.path.exists(INDEX_PATH):
    print("✅ База знаний найдена! Мгновенно загружаем с диска...")
    vectorstore = FAISS.load_local(
        INDEX_PATH, 
        embeddings, 
        allow_dangerous_deserialization=True
    )
else:
    print("🔍 Индекс не найден. Начинаем индексацию документов с нуля...")
    
    # Загружаем PDF
    pdf_loader = DirectoryLoader('./docs/',
                                glob="**/*.pdf",
                                loader_cls=PyPDFLoader,
                                recursive=True)

    # Загружаем TXT (с явным указанием кодировки)
    txt_loader = DirectoryLoader('./docs/',
                                glob="**/*.txt",
                                loader_cls=TextLoader,
                                loader_kwargs={'encoding': 'utf-8'},
                                recursive=True)

    try:
        # Теперь загружаем документы только здесь, внутри else
        loaded_docs = pdf_loader.load() + txt_loader.load()
        
        if not loaded_docs:
            print("❌ Ошибка: В папке ./docs/ нет подходящих файлов!")
            exit()
            
        print(f"📄 Загружено объектов: {len(loaded_docs)}")
        
        # Нарезка на фрагменты
        splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=100)
        splits = splitter.split_documents(loaded_docs)
        print(f"✂️ Создано фрагментов текста: {len(splits)}")
        
        # Создаем векторное хранилище и сохраняем его
        vectorstore = FAISS.from_documents(splits, embeddings)
        vectorstore.save_local(INDEX_PATH)
        print(f"💾 Индекс успешно создан и сохранен в папочку '{INDEX_PATH}'")
        
    except Exception as e:
        print(f"❌ Критическая ошибка при индексации: {e}")
        exit()

# Теперь у нас точно есть vectorstore (либо с диска, либо свежесобранный)
retriever = vectorstore.as_retriever(search_kwargs={"k": 8})


# --- 3. СОЗДАНИЕ ЦЕПОЧЕК (Пункт 7 ТЗ: 2 цепочки) ---
# Создаем базовый эндпоинт
#было ещё max_tokens, но он не поддерживается в Ollama, так что убрал. Если нужно ограничить длину ответа, можно сделать это на уровне шаблона или парсера.

# Оборачиваем его в чат-модель (это решит проблему с 'conversational')
llm = ChatOllama(model="qwen2.5:14b", temperature=0.3)


# Функция для склейки документов в один текст
def combine_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# ЦЕПОЧКА №1: Поиск и подготовка контекста
# Она берет вопрос пользователя и превращает его в найденные куски текста
retrieval_chain = (
    {"context": retriever | combine_docs, "question": RunnablePassthrough()}
)

# ЦЕПОЧКА №2: Генерация ответа на основе контекста
# Она берет результат первой цепочки и выдает финальный текст

# Создаем шаблон для чата
prompt = ChatPromptTemplate.from_messages([
    ("system", "Ты — профессиональный технический ассистент, ведущий инженер по вакуумному и автоматизированному оборудованию. "
            "Используй только предоставленный контекст для ответа на вопрос."
            "В твоём распоряжении база знаний, разделенная на категории:\n"
            "1. ЛИЧНЫЕ ЗАМЕТКИ (txt): Здесь информация про ПР102, МКОН, датчики протечки, регистры и примеры кода.\n"
            "2. ТЕХНИЧЕСКИЕ МАНУАЛЫ (pdf): Инструкции по эксплуатации насосов Varian/Agilent моделей Turbo-V 301 и Turbo-V 550/551.\n\n"
            "ПРАВИЛА ОТВЕТА:\n"
            "- Если вопрос о коде и его примерах на pymodbus, датчике протечки, регистрах или автоматизации, бери данные из категории 1.\n"
            "- Если вопрос о параметрах, ошибках или обслуживании насосов (301/550/551), бери данные из категории 2.\n"
            "Важное уточнение - в файлах второй категории документации на разных языках. ты должен брать части исключительно на английском языке(по возможности переводя на русский)"
            "- Если вопрос о МКОН или ПР102, ищи данные в обеих категориях.\n"
            "- Если в контексте нет точного ответа, скажи: 'В моих документах нет информации об этом', не выдумывай.\n"
            "Отвечай четко и по делу на русском языке.\n\n"
            "Контекст:\n{context}"),
    ("human", "{question}"),
])
generation_chain = prompt | llm | StrOutputParser()

# Итоговая цепочка (Chain 1 | Chain 2)
full_rag_chain = (
    {
        # Берем значение по ключу "question" и отдаем его ретриверу
        "context": itemgetter("question") | retriever, 
        # Просто пробрасываем вопрос дальше для промпта
        "question": itemgetter("question") 
    }
    | prompt
    | llm
    | StrOutputParser()
)

# --- 4. WHISPER (Аудио модальность) ---
print("Загружаем Whisper...")
# Модель medium идеально влезет в твои 16Гб VRAM вместе с Qwen
whisper_model = WhisperModel("medium", device="cuda", compute_type="float16")

def transcribe(audio_path):
    segments, _ = whisper_model.transcribe(audio_path, language="ru")
    return "".join([s.text for s in segments])

# --- 5. ТЕЛЕГРАМ БОТ ---
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    kb = [['Схема Master/Slave', 'Настройка ПР102']]
    await update.message.reply_text(
        "Бот ФИАН-ОВЕН запущен. Можешь писать или слать голос.",
        reply_markup=ReplyKeyboardMarkup(kb, resize_keyboard=True)
    )


async def handle_any(update: Update, context: ContextTypes.DEFAULT_TYPE):
    # Если сообщения нет (например, нажали кнопку, которая не шлет текст), выходим
    if not update.message:
        return

    uid = update.message.chat_id
    
    # Обработка голоса
    if update.message.voice:
        msg = await update.message.reply_text("⏳ Распознаю голос...")
        file = await context.bot.get_file(update.message.voice.file_id)
        await file.download_to_drive("voice.ogg")
        result = transcribe("voice.ogg")
        user_input = result["text"]
        await msg.edit_text(f"🎤 Вы сказали: {user_input}")
    else:
        user_input = update.message.text
        if not user_input:
            return # Игнорируем пустые сообщения

    # Показываем статус "печатает" (Исправлено для v20+)
    #await context.bot.send_chat_action(chat_id=update.effective_message.chat_id, action="typing")
    await context.bot.send_chat_action(chat_id=update.effective_chat.id, action="typing")

# Запуск RAG-цепочки (ключ "question" должен совпадать с ключом в full_rag_chain)
    try:
        # Передаем словарь с ключом "question" 
        response = full_rag_chain.invoke({"question": user_input}) 
        
        # Если response возвращает объект (BaseMessage), берем только текст
        # Безопасное извлечение текста (на случай, если парсер не сработал)
        final_text = response.content if hasattr(response, 'content') else str(response)
        
        await update.message.reply_text(final_text)
    except Exception as e:
        import traceback
        print(f"Ошибка цепочки: {e}")
        traceback.print_exc() # Это выведет в консоль подробности, где именно сбой
        await update.message.reply_text("Извини, произошла ошибка при генерации ответа.")


if __name__ == "__main__":
    app = Application.builder().token(TELEGRAM_TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(MessageHandler(filters.TEXT | filters.VOICE, handle_any))
    print("Бот в эфире!")
    app.run_polling()