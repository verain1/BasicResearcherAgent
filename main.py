from dotenv import load_dotenv
import os

load_dotenv()
API_KEY = os.getenv("ANTHROPIC_API_KEY")

from langchain_anthropic import ChatAnthropic
from langchain_core.prompts.chat import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel

''' llm = ChatAnthropic(model="claude-sonnet-4-5", max_tokens=500) 
response = llm.invoke("Tell me in 10 word, who was osho?") 
print(response) 

IF WE USE THIS CODE, THEN WE'LL GET A LOT OF IRRELEVANT DATA IN THE RESPONSE. 
SO WE NEED TO SPECIFY A PROMPT_TEMPLATE SO WE GET THE RELEVANT DATA ONLY. 
'''

# Specify all of the fields that want as output from the LLM.
class ResearchResponse(BaseModel):
    topic: str
    summary: str
    source: list[str]
    tools_used: list[str]

#Creating a parser
parser = PydanticOutputParser(pydantic_object=ResearchResponse)

#Setting up the prompt template
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", """
         You are a research assistant. Provide concise and relevant information.
         Answer the user's query and use the necessary tools.
         Wrap the output in this format and provide no other text \n {format_instructions}
         Don't go over 30 words in the summary field. Thank you!
        """),
        ("placeholder", "{chat_history}"),
        ("human","{query}"),
        ("placeholder", "{agent_scratchpad}"),
    ]
).partial(format_instructions=parser.get_format_instructions())


if API_KEY:
    llm = ChatAnthropic(model="claude-sonnet-4-5", max_tokens=500)

    # Format the prompt with variables
    formatted_prompt = prompt.format_prompt(
        chat_history=[],                     # Must be a list
        query="Tell me about the life of osho?", # String
        agent_scratchpad=[]                  # Must be a list, not string
    )

    # Convert to messages for the LLM
    raw_response = llm.invoke(formatted_prompt.to_messages())

    # print(raw_response)
    '''
    To see the output in the desired format, we need to parse it using the parser we created earlier. We'll use the parser which we created.
    '''

    try:
        # Extract text content from the AIMessage
        response_text = raw_response.content
        # Parse the response using Pydantic
        structured_response = parser.parse(response_text)
        # Access fields directly (no .get())
        print("Topic:", structured_response.topic)
        print("Summary:", structured_response.summary)
        print("Sources:", structured_response.source)
        print("Tools Used:", structured_response.tools_used)
    
    except Exception as e:
        print("Error parsing response:", e, raw_response)

else:
    print("API key not found.")