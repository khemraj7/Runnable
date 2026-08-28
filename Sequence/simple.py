from dotenv import load_dotenv
load_dotenv()

from langchain_mistralai import ChatMistralAI

model = ChatMistralAI(
    model="mistral-large-latest", temperature =0 
)

response = model.invoke("Hello, how are you?")

print("--------------------Ai Response---------------------")
print(response.content)