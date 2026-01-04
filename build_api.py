#!/usr/bin/env -S uv run --quiet --script
# /// script
# dependencies = [
#   "pydantic",
#   "openai-agents>=0.6.4",
#   "requests",
#   "snoop",
#   "beautifulsoup4",
#   "aiohttp",
#   "markdown-it-py",
#   "datamodel-code-generator",
#   "termcolor==3.1.0",
#   "pydantic>=2.12.0",
#   "google-genai>=1.40.0",
#   "playwright==1.55.0",
#   "browserbase==1.4.0",
#   "rich",
#   "pytest",
# ]
# ///
import os
import sys
import json
import types
import asyncio
import logging
import pathlib
import tempfile
import textwrap
import traceback
import importlib
import subprocess
from typing import Any

import aiohttp
from bs4 import BeautifulSoup
from markdown_it import MarkdownIt
from pydantic import BaseModel, ValidationError
from datamodel_code_generator.model.pydantic_v2 import UnionMode
from datamodel_code_generator.config import GenerateConfig
GenerateConfig.model_rebuild()
from datamodel_code_generator import InputFileType, generate, DataModelType
from agents import Agent, Runner, function_tool, RunContextWrapper
from agents import AsyncOpenAI, OpenAIChatCompletionsModel, RunConfig

import snoop

import usa_gov

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(pathlib.Path(__file__).stem)


def my_custom_error_function(context: RunContextWrapper[Any], error: Exception) -> str:
    """A custom function to provide a user-friendly error message."""
    logger.error(
        f"A tool call failed with the following error:\n{'\n'.join(traceback.format_exception(type(error), error, error.__traceback__))}",
        file=sys.stderr,
    )
    return "An internal server error occurred. Please try again later."


OREGON_COUNTIES = {
    "oregon": {
        "baker county": "http://www.bakercounty.org",
        "benton county": "https://www.bentoncountyor.gov/",
        "clackamas county": "https://www.clackamas.us/",
        "clatsop county": "https://www.clatsopcounty.gov/",
        "columbia county": "https://www.columbiacountyor.gov/",
        "coos county": "https://www.co.coos.or.us/",
        "crook county": "https://co.crook.or.us/",
        "curry county": "https://www.currycountyor.gov/",
        "deschutes county": "https://www.deschutes.org/",
        "douglas county": "https://www.douglascountyor.gov/",
        "gilliam county": "https://www.gilliamcountyor.gov/",
        "grant county": "https://grantcountyoregon.net/",
        "harney county": "https://harneycountyor.gov/",
        "hood river county": "https://www.hoodrivercounty.gov/",
        "jackson county": "https://jacksoncountyor.gov/",
        "jefferson county": "https://www.jeffco.net/",
        "josephine county": "https://www.josephinecounty.gov/",
        "klamath county": "https://www.klamathcounty.org/",
        "lake county": "https://www.lakecountyor.org/",
        "lane county": "https://www.lanecounty.org/",
        "lincoln county": "https://www.co.lincoln.or.us/",
        "linn county": "https://www.linncountyor.gov/",
        "malheur county": "https://www.malheurco.org/",
        "marion county": "https://www.co.marion.or.us/",
        "morrow county": "https://www.morrowcountyor.gov/",
        "multnomah county": "https://multco.us/",
        "polk county": "https://www.polkcountyor.gov/",
        "sherman county": "https://www.co.sherman.or.us/",
        "tillamook county": "https://www.tillamookcounty.gov/",
        "umatilla county": "https://www.co.umatilla.or.us/",
        "union county": "https://unioncountyor.gov/",
        "wallowa county": "https://www.co.wallowa.or.us/",
        "wasco county": "https://www.wascocountyor.gov/",
        "washington county": "https://www.washingtoncountyor.gov/",
        "wheeler county": "https://www.wheelercountyoregon.com/",
        "yamhill county": "https://www.yamhillcounty.gov/",
    }
}


@function_tool(failure_error_function=my_custom_error_function)
def oregon_county_website_urls() -> dict:
    global OREGON_COUNTIES
    return OREGON_COUNTIES


@function_tool(failure_error_function=my_custom_error_function)
def browse_the_web_with_a_webbrowser(
    initial_url: str, prompt_for_sub_agent_which_controls_browser: str
) -> dict:
    with tempfile.TemporaryDirectory() as tempdir:
        result_file = pathlib.Path(tempdir, "result.json").resolve()

        cmd = [
            sys.executable,
            "main.py",
            "--query",
            prompt_for_sub_agent_which_controls_browser,
            "--result-file",
            str(result_file),
            "--initial_url",
            initial_url,
        ]

        # Wayland support
        if "DISPLAY" not in os.environ:
            cmd.insert(0, "xvfb-run")

        subprocess.run(
            cmd,
            cwd=str(pathlib.Path(__file__).parent.joinpath("computer-use-preview")),
        )

        result_json = result_file.read_text()
        return json.loads(result_json)


def make_browser_agent(**kwargs):
    agent = Agent(
        name="Web browser agent",
        instructions="Navigate the web and do work on webpage contents or save results. Use tools provided. You MUST always call a tool which will return URL(s) in it's reponse use one of these tool call respones to decide what the initial_url should be (if you are going to call the browse_the_web_with_a_webbrowser tool and an inital url is not given in the user query",
        # TODO Dynamicly write and add tools
        tools=[
            browse_the_web_with_a_webbrowser,
            oregon_county_website_urls,
            function_tool(usa_gov.get_state_government_urls),
        ],
        **kwargs,
    )
    return agent


# triage_agent = Agent(
#     name="Triage agent",
#     instructions="Handoff to the appropriate agent based on the language of the request.",
#     handoffs=[spanish_agent, develop_   ],
#     output_type=CalendarEvent,
# )


class CountyPropertySearch(BaseModel):
    url: str


class GetValidCountyAddress(BaseModel):
    address: str


class CountyAddressURL(BaseModel):
    url: str


class CountyAddressPage(BaseModel):
    html: str


class CountyAddressParser(BaseModel):
    typescript: str
    jsonschema: str


class CountyAddressParsed(BaseModel):
    code: str


async def make_county_property_search(
    agents: dict,
    outputs: dict,
    cache_dir_path: pathlib.Path,
    state: str,
    county: str,
) -> CountyPropertySearch:
    output_type = CountyPropertySearch
    agent = output_type.__qualname__
    cache_path = cache_dir_path.joinpath(f"{agent}.json")
    query = f"Navigate as needed. Return property info search url for the state of {state}'s {county} county. Be sure not to return GIS related URL. We want some URL that is most likely assoicated with Assessment and Taxation."
    logger.info(f"Running agent {agent} with query: {query}")
    cache_path = cache_dir_path.joinpath(f"{agent}.json")
    if cache_path.exists():
        last_result_final_output = output_type.model_validate_json(cache_path.read_text())
    else:
        agents[agent] = make_browser_agent(output_type=output_type)
        result = await Runner.run(agents[agent], input=query)
        last_result_final_output = result.final_output
        cache_path.write_text(last_result_final_output.model_dump_json(indent=2))
    outputs[agent] = last_result_final_output
    logger.info(f"Result of agent {agent} run: {last_result_final_output}")
    return last_result_final_output


async def make_get_valid_county_address(
    agents: dict,
    outputs: dict,
    cache_dir_path: pathlib.Path,
    state: str,
    county: str,
) -> GetValidCountyAddress:
    output_type = GetValidCountyAddress
    agent = output_type.__qualname__
    cache_path = cache_dir_path.joinpath(f"{agent}.json")
    query = f"Navigate as needed. Use open street maps. Find a regular house's address in the state of {state}'s {county} county."
    logger.info(f"Running agent {agent} with query: {query}")
    if cache_path.exists():
        last_result_final_output = output_type.model_validate_json(cache_path.read_text())
    else:
        agents[agent] = make_browser_agent(output_type=output_type)
        result = await Runner.run(agents[agent], input=query)
        last_result_final_output = result.final_output
        cache_path.write_text(last_result_final_output.model_dump_json(indent=2))
    outputs[agent] = last_result_final_output
    logger.info(f"Result of agent {agent} run: {last_result_final_output}")
    return last_result_final_output


async def make_county_address_url(
    agents: dict,
    outputs: dict,
    cache_dir_path: pathlib.Path,
    state: str,
    county: str,
) -> CountyAddressURL:
    url = outputs[CountyPropertySearch.__qualname__].url
    address = outputs[GetValidCountyAddress.__qualname__].address

    output_type = CountyAddressURL
    agent = output_type.__qualname__
    cache_path = cache_dir_path.joinpath(f"{agent}.json")
    query = f"Navigate as needed. Using an initial URL of {url!r} which provides search functionality, search for the address of {address!r}. Return the URL describing the property at that address."
    logger.info(f"Running agent {agent} with query: {query}")
    if cache_path.exists():
        last_result_final_output = output_type.model_validate_json(cache_path.read_text())
    else:
        agents[agent] = make_browser_agent(output_type=output_type)
        result = await Runner.run(agents[agent], input=query)
        last_result_final_output = result.final_output
        cache_path.write_text(last_result_final_output.model_dump_json(indent=2))
    outputs[agent] = last_result_final_output
    logger.info(f"Result of agent {agent} run: {last_result_final_output}")
    return last_result_final_output


async def make_county_address_page(
    agents: dict,
    outputs: dict,
    cache_dir_path: pathlib.Path,
    state: str,
    county: str,
    url: str,
) -> CountyAddressPage:
    output_type = CountyAddressPage
    agent = output_type.__qualname__
    cache_path = cache_dir_path.joinpath(f"{agent}.json")
    logger.info(f"Running operation {agent} with: {url}")
    headers = {
        # TODO Get this from search page
        # "Referer": "https://multcoproptax.com/Property-Search-Subscribed?searchtext="
    }
    if cache_path.exists():
        last_result_final_output = output_type.model_validate_json(cache_path.read_text())
    else:
        html = "<p>error </p>"
        soup = BeautifulSoup(html, 'html.parser')
        count = 0
        while "error " in soup.get_text().lower():
            if count >= 100:
                logger.warning(f"Page had error 100 times: \n{soup.get_text()}\n\n")
                import time
                time.sleep(10)
                break
            logger.info(f"{agent} retry count: {count}")
            async with aiohttp.ClientSession(headers=headers) as session:
                async with session.get(url) as response:
                    html = (await response.read()).decode(errors="ignore")
            soup = BeautifulSoup(html, 'html.parser')
            count += 1
        last_result_final_output = output_type(
            html=html,
        )
        cache_path.write_text(last_result_final_output.model_dump_json(indent=2))
    outputs[agent] = last_result_final_output
    logger.info(f"Result of operation {agent} run len(last_result_final_output.html): {len(last_result_final_output.html)}")
    return last_result_final_output


async def make_county_address_parser(
    agents: dict,
    outputs: dict,
    cache_dir_path: pathlib.Path,
    html: str,
    *,
    debug_trace: str | None = None,
    last_generated_typescript: str | None = None,
    last_generated_jsonschema: str | None = None,
) -> CountyAddressParser:
    gemini_api_key = os.environ["GEMINI_API_KEY"]
    external_client = AsyncOpenAI(
        api_key=gemini_api_key,
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    )
    model = OpenAIChatCompletionsModel(
        model="gemini-2.5-flash",
        openai_client=external_client,
    )
    config = RunConfig(
        model=model,
        model_provider=external_client,
        tracing_disabled=True,
    )

    output_type = CountyAddressParser
    agent = output_type.__qualname__
    cache_path = cache_dir_path.joinpath(f"{agent}.json")
    query = ""
    if not debug_trace:
        query += textwrap.dedent(
            """
            You will be given an HTML page.
            """[1:]
        )
    else:
        query += textwrap.dedent(
            """
            You will be given an HTML page, the not working typescript, the
            not working jsonschema, and the debug trace from last execution.

            The stack trace was:

            ```
            """[1:]
        )
        query += debug_trace + "\n"
        query += textwrap.dedent(
            """
            ```

            The previous not working typescript was:

            ```typescript
            """[1:]
        )
        query += last_generated_typescript + "\n"
        query += textwrap.dedent(
            """
            ```

            The previous jsonschema was:

            ```json
            """[1:]
        )
        query += last_generated_jsonschema + "\n"
        query += textwrap.dedent(
            """
            ```
            """[1:]
        )
    query += "\n\n"
    query += textwrap.dedent(
        """
        You MUST return two markdown blocks.

        One you MUST return a valid typescript program which can be executed in
        deno JavaScript runtime which accepts the HTML from stdin and outputs
        only a JSON object to stdout which describes the property detailed by
        the HTML document.

        Two you MUST also return a valid json block of jsonschema which
        describes the output of the program when executed, the top level object
        title MUST always be \"Property Details\", \"owner name\" MUST be a top
        level property of the top level object.

        Use deno_dom library to parse the DOM

        ```typescript
        import { DOMParser } from "https://deno.land/x/deno_dom/deno-dom-wasm.ts";
        ```

        Here is an example of reading from stdin in Deno:

        ```typescript
        const decoder = new TextDecoder();
        for await (const chunk of Deno.stdin.readable) {
          const text = decoder.decode(chunk);
          // do something with the text
        }
        ```
        """[1:]
    )
    logger.info(f"Running agent {agent} with query: {query}")
    if cache_path.exists() and not debug_trace:
        last_result_final_output = output_type.model_validate_json(cache_path.read_text())
    else:
        agents[agent] = Agent(name="HTML to deno runtime parser", instructions=query, model=model)
        result = await Runner.run(agents[agent], html, run_config=config)

        # Extract the code block
        md = MarkdownIt()
        tokens = md.parse(result.final_output)
        code_blocks_content = {}
        for token in tokens:
            if token.type == "fence":
                code_blocks_content[token.info] = token.content

        last_result_final_output = output_type(
            typescript=code_blocks_content["typescript"],
            jsonschema=code_blocks_content["json"],
        )

        cache_path.write_text(last_result_final_output.model_dump_json(indent=2))
    outputs[agent] = last_result_final_output
    logger.info(f"Result of agent {agent} run: {last_result_final_output}")
    return last_result_final_output


class CountyAddressParserError(Exception):
    def __init__(self, *, debug_trace: str, typescript: str, jsonschema: str):
        self.debug_trace = debug_trace
        self.typescript = typescript
        self.jsonschema = jsonschema


async def make_property_details(
    agents: dict,
    outputs: dict,
    cache_dir_path: pathlib.Path,
    state: str,
    county: str,
    html: str,
    typescript: str,
    jsonschema: str,
) -> CountyAddressParser:
    agent = "GenerateOutputModel"
    logger.info(f"Running operation {agent}")

    with tempfile.TemporaryDirectory() as tempdir:
        module_name = f"{state}_{county}_property_address_model"
        model_path = pathlib.Path(tempdir, "model.py").resolve()

        config = GenerateConfig(
            input_file_type=InputFileType.JsonSchema,
            input_filename="schema.json",
            output_model_type=DataModelType.PydanticV2BaseModel,
        )
        model_code = generate(jsonschema, config=config)
        model_path.write_text(model_code + "\n\nPropertyDetails.model_rebuild()")

        spec = importlib.util.spec_from_file_location(module_name, model_path)
        module = importlib.util.module_from_spec(spec)
        # Registers the module in sys.modules (important for dependencies/reloading)
        # sys.modules[module_name] = module
        spec.loader.exec_module(module)

        PropertyDetails = module.PropertyDetails
        # PropertyDetails.model_rebuild()

    snoop.pp(PropertyDetails)
    output_type = PropertyDetails
    agent = output_type.__qualname__
    cache_path = cache_dir_path.joinpath(f"{agent}.json")
    if cache_path.exists():
        cache_path.unlink()
    # print(BeautifulSoup(html, 'html.parser').get_text())
    if cache_path.exists():
        last_result_final_output = output_type.model_validate_json(cache_path.read_text())
    else:
        with tempfile.TemporaryDirectory(delete=False) as tempdir:
            typescript_path = pathlib.Path(tempdir, "parser.ts").resolve()
            html_path = pathlib.Path(tempdir, "input.html").resolve()
            typescript_path.write_text(typescript)
            html_path.write_text(html)
            with open(html_path, "rb") as html_fileobj:
                # TODO Path to deno
                cmd = ["deno", "run", "--allow-all", "-q", str(typescript_path.resolve())]
                logger.info(f"Running command: {cmd}")
                try:
                    proc = subprocess.run(
                        cmd,
                        stdin=html_fileobj,
                        cwd=tempdir,
                        capture_output=True,
                        check=True
                    )
                except subprocess.CalledProcessError as error:
                    logger.error(f"Error calling {cmd}:\n{error.stderr.decode()}")
                    raise CountyAddressParserError(
                        debug_trace=error.stderr.decode(),
                        typescript=typescript,
                        jsonschema=jsonschema,
                    )
                output = proc.stdout.decode()
                snoop.pp(output)
                try:
                    last_result_final_output = PropertyDetails.model_validate_json(output)
                except ValidationError as error:
                    raise CountyAddressParserError(
                        debug_trace='\n'.join(traceback.format_exception(type(error), error, error.__traceback__)),
                        typescript=typescript,
                        jsonschema=jsonschema,
                    )
            last_result_final_output = PropertyDetails.model_validate_json(output)
        cache_path.write_text(last_result_final_output.model_dump_json(indent=2))
    outputs[agent] = last_result_final_output
    snoop.pp(last_result_final_output)
    logger.info(f"Result of operation {agent} run last_result_final_output: {last_result_final_output.owner_name}")
    return last_result_final_output


async def main():
    # result = await Runner.run(agent, input="JSON object which lists boroughs, counties, or similar for each state (IMPORTANT, this time only do Oregon). Return their website link for each. Top level keys should be state slugs, then nest JSON object of county slugs (lowercase and use spaces instead of hyphens) mapped to keys of each county's URL")

    agents = {}
    outputs = {}

    state = "oregon"
    # county = "washington"
    county = "multnomah"
    county = "clackamas"

    state = state.lower().replace(" ", "_")
    county = county.lower().replace(" ", "_")

    cache_dir_path = pathlib.Path(__file__).parent.joinpath(
        ".cache", state, county,
    )
    cache_dir_path.mkdir(exist_ok=True, parents=True)

    await make_county_property_search(
        agents,
        outputs,
        cache_dir_path,
        state,
        county,
    )

    await make_get_valid_county_address(
        agents,
        outputs,
        cache_dir_path,
        state,
        county,
    )

    # TODO Intercept /quick search on type and or search page intermediate to
    # grab property ID and party ID
    await make_county_address_url(
        agents,
        outputs,
        cache_dir_path,
        state,
        county,
    )


    url = outputs[CountyAddressURL.__qualname__].url

    await make_county_address_page(
        agents,
        outputs,
        cache_dir_path,
        state,
        county,
        url,
    )


    html = outputs[CountyAddressPage.__qualname__].html

    debug_trace = ""
    last_generated_typescript = None
    last_generated_jsonschema = None

    while debug_trace is not None:
        last_result_final_output = await make_county_address_parser(
            agents,
            outputs,
            cache_dir_path,
            html,
            debug_trace=debug_trace,
            last_generated_typescript=last_generated_typescript,
            last_generated_jsonschema=last_generated_jsonschema,
        )


        html = outputs[CountyAddressPage.__qualname__].html
        typescript = outputs[CountyAddressParser.__qualname__].typescript
        jsonschema = outputs[CountyAddressParser.__qualname__].jsonschema

        try:
            last_result_final_output = await make_property_details(
                agents,
                outputs,
                cache_dir_path,
                state,
                county,
                html,
                typescript,
                jsonschema,
            )
            debug_trace = None
        except CountyAddressParserError as error:
            last_generated_typescript = error.typescript
            last_generated_jsonschema = error.jsonschema
            debug_trace = error.debug_trace


if __name__ == "__main__":
    asyncio.run(main())
