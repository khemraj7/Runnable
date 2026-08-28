from dotenv import load_dotenv
load_dotenv()

# import modules
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda

# model
model = ChatMistralAI(
    model="mistral-small-latest", temperature =0
    )

# prompt 
# 1 code generator prompt
code_generator_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant that provides information about various topics."),
    ("human", "Please generate a code snippet in javascript for the following task: {task}.")
])

# 2 code explainer prompt
code_explainer_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant that provides information about various topics."),
    ("human", "Please explain the following code snippet in javascript : {code_snippet}.")
])

# Output parser
output_parser = StrOutputParser()


# run
seq1 = code_generator_prompt | model | output_parser
seq2 = RunnableParallel({
    "code_generator": RunnablePassthrough(),
    "code_explainer": code_explainer_prompt | model | output_parser
},
)

chain = seq1 | seq2

response = chain.invoke({"task": "Write a Python function to calculate the factorial of a number."})

print("--------------------Ai Response---------------------")
print("Code Generator Response:")
print(response["code_generator"])

print("------------------------------------------------------------------------------------------------------------")

print("Code Explainer Response:")
print(response["code_explainer"])

