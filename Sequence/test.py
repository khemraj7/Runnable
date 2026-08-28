from dotenv import load_dotenv
load_dotenv()

import os
# os.getenv("MISTRAL_API_KEY")
print( os.getenv("MISTRAL_API_KEY"))
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser



# model
model = ChatMistralAI(
    model="mistral-small-latest", temperature =0
    )

# prompt
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant that provides information about various topics."),
    ("human", "Please explain the topic: {topic} in detail.")
])

# Output parser
output_parser = StrOutputParser()


# # Fomatted Prompts
# fomratted_prompt = prompt.format_messages(topic="Ohm's Law")

# # invoke response
# response = model.invoke(fomratted_prompt)


# # parse response
# parsed_response = output_parser.parse(response.content)

# print("--------------------Ai Response---------------------")
# print(parsed_response)

# Here, We use runnable instead of invoke seperately. 
# The runnable will take care of the prompt, model and output parser in one go.

# chain: prompt -> model -> parser
chain = prompt | model | output_parser

# invoke
response = chain.invoke({"topic": "Ohm's Law"})

print("--------------------Ai Response---------------------")
print(response)



