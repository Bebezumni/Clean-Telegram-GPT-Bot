import os
import pickle
from aiogram import Bot, Dispatcher, types
from aiogram.filters import Command
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
import asyncio

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

BOT_TOKEN = os.getenv('BOT_TOKEN')
OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')
HISTORY_LIMIT = int(os.getenv('HISTORY_LIMIT', 10))
HISTORY_FILE_PATH = os.getenv('HISTORY_FILE_PATH', 'conversation_history.pkl')

if not BOT_TOKEN:
    raise ValueError("Переменная окружения BOT_TOKEN не задана")
if not OPENAI_API_KEY:
    raise ValueError("Переменная окружения OPENAI_API_KEY не задана")

bot = Bot(token=BOT_TOKEN)
dp = Dispatcher()

# Словарь в котором хранится история диалогов каждого пользователя
conversation_history = {}

def load_conversation_history():
    global conversation_history
    if os.path.exists(HISTORY_FILE_PATH):
        try:
            with open(HISTORY_FILE_PATH, 'rb') as file:
                conversation_history = pickle.load(file)
        except (pickle.PickleError, EOFError):
            conversation_history = {}

def save_conversation_history():
    try:
        with open(HISTORY_FILE_PATH, 'wb') as file:
            pickle.dump(conversation_history, file)
    except pickle.PickleError:
        print("Ошибка сохранения истории диалогов")

def get_user_history(user_id):
    if user_id not in conversation_history:
        conversation_history[user_id] = []
    return conversation_history[user_id]

def reset_user_history(user_id):
    conversation_history[user_id] = []
    save_conversation_history()

@dp.message(Command("start"))
async def cmd_start(message: types.Message):
    """Handle /start command."""
    reset_user_history(message.from_user.id)
    welcome_text = (
        "Привет! Я телеграм-бот, который использует ChatGPT для генерации текста.\n\n"
        "Отправь мне любое сообщение, и я отвечу тебе с помощью ChatGPT.\n"
        "Для начала нового разговора используй команду /start или нажми кнопку 'Новый запрос'."
    )
    
    keyboard = types.ReplyKeyboardMarkup(
        keyboard=[
            [types.KeyboardButton(text="Новый запрос")]
        ],
        resize_keyboard=True
    )
    
    await message.answer(welcome_text, reply_markup=keyboard)

@dp.message(Command("help"))
async def cmd_help(message: types.Message):
    help_text = (
        "Я - телеграм-бот, который использует ChatGPT для генерации текста.\n\n"
        "Вот что я умею:\n"
        "- Отвечать на любые текстовые сообщения с помощью ChatGPT\n"
        "- Сохранять историю диалога для более качественного общения\n"
        "- Сбрасывать историю по команде /start или по нажатию кнопки 'Новый запрос'\n\n"
        "Просто напиши мне сообщение, и я отвечу!"
    )
    await message.answer(help_text)

@dp.message(lambda message: message.text == "Новый запрос")
async def new_request(message: types.Message):
    reset_user_history(message.from_user.id)
    response = "История диалога сброшена. Можете начать новый разговор."
    await message.answer(response)

@dp.message()
async def handle_message(message: types.Message):
    user_id = message.from_user.id
    user_input = message.text

    await bot.send_chat_action(chat_id=message.chat.id, action="typing")

    history = get_user_history(user_id)

    model_name = os.getenv('OPENAI_MODEL_NAME', 'gpt-5-mini')
    api_base = os.getenv('OPENAI_API_BASE', None)

    chat_model_kwargs = {
        'openai_api_key': OPENAI_API_KEY,
        'model_name': model_name,
        'temperature': 0.7
    }

    if api_base:
        chat_model_kwargs['openai_api_base'] = api_base

    chat_model = ChatOpenAI(**chat_model_kwargs)

    try:
        messages = [SystemMessage(content=(
            "Ты — дружелюбный и информативный Telegram‑бот.\n"
            "Твоя задача — отвечать на сообщения пользователей быстро, точно и вежливо."
        ))]

        for msg in history:
            messages.append(HumanMessage(content=msg['input']))
            messages.append(SystemMessage(content=msg['response']))

        messages.append(HumanMessage(content=user_input))

        response = chat_model.invoke(messages)
        response_text = response.content

        history.append({
            'input': user_input,
            'response': response_text
        })
        
        if len(history) > HISTORY_LIMIT:
            history = history[-HISTORY_LIMIT:]
            conversation_history[user_id] = history

        save_conversation_history()

        await message.answer(response_text)

    except Exception as e:
        error_msg = f"Произошла ошибка при обработке вашего запроса: {str(e)}"
        await message.answer(error_msg)

async def main():
    load_conversation_history()
    await dp.start_polling(bot)

if __name__ == "__main__":
    asyncio.run(main())