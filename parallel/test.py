from dotenv import load_dotenv
load_dotenv()

# Import modules
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnableLambda

# model
model = ChatMistralAI(
    model="mistral-small-latest", temperature =0
    )

# Two different promptss to run in parallel
# prompt
short_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant that provides information about various topics."),
    ("human", "Please explain the topic: {topic} in short in 1-2 lines.")
])

detailed_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant that provides information about various topics."),
    ("human", "Please explain the topic: {topic} in detail and provide examples.")
])

# Output parser
output_parser = StrOutputParser()

# RunnableParallel: This class allows you to run multiple tasks in parallel. It takes a list of runnables and executes them concurrently.
# Here, We use RunnableParallel to run multiple tasks in parallel. Each task will take care of the prompt, model and output parser in one go.
# chain: prompt -> model -> parser

# for single input for both prompts, we can use RunnableParallel to run both prompts in parallel and get the response in one go.
# chain = RunnableParallel({
#     "short" : short_prompt | model | output_parser,
#     "detailed" : detailed_prompt | model | output_parser
# })

# multi inputs for both prompts, we can use RunnableParallel to run both prompts in parallel and get the response in one go.
chain = RunnableParallel({
    "short" : RunnableLambda(lambda x: x["short"]) | short_prompt | model | output_parser,
    "detailed" : RunnableLambda(lambda x: x["detailed"]) | detailed_prompt | model | output_parser
})

# Single input for both prompts
# response = chain.invoke({"topic": "Ohm's Law"})

response = chain.invoke({
    "short": {"topic": "Agentic Ai"},
    "detailed": {"topic": "Generative Ai"}
})

print("--------------------Ai Response---------------------")

print("Short Response:")
print(response["short"])

print("Detailed Response:")
print(response["detailed"])


