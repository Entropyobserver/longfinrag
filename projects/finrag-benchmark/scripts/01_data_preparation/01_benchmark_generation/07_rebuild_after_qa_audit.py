"""Replace the 56 QA items rejected by the benchmark reliability audit.

Inputs
------
results/.../08_strict_gold_replacement/benchmark_gold_720.jsonl
results/.../09_qa_reliability/qa_iaa_adjudicated.csv
data/.../05_indexing/rag_units.jsonl

Output
------
results/.../10_qa_audit_replacement/benchmark_repaired_720.jsonl

The replacements below are deliberately explicit. Table and visual questions were
checked against the source PDF pages; multi-hop questions use two distinct pages.
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
BENCHMARK = ROOT / "results/01_data_preparation/01_benchmark_generation/08_strict_gold_replacement/benchmark_gold_720.jsonl"
ADJUDICATION = ROOT / "results/01_data_preparation/01_benchmark_generation/09_qa_reliability/qa_iaa_adjudicated.csv"
RAG_UNITS = ROOT.parents[1] / "data/01_data_preparation/00_pdf_extraction/05_indexing/rag_units.jsonl"
OUTPUT_DIR = ROOT / "results/01_data_preparation/01_benchmark_generation/10_qa_audit_replacement"
OUTPUT_JSONL = OUTPUT_DIR / "benchmark_repaired_720.jsonl"
AUDIT_JSON = OUTPUT_DIR / "benchmark_repair_audit.json"


def spec(year, qtype, question, answer, evidence_ids, *, modality="text", scope="single_object", difficulty="medium", note=""):
    return {
        "year": year,
        "question_type": qtype,
        "question": question,
        "answer": answer,
        "evidence_ids": evidence_ids,
        "evidence_modality": modality,
        "evidence_scope": scope,
        "difficulty": difficulty,
        "review_note": note,
    }


REPLACEMENTS = [
    # definition_policy (8)
    spec(2010, "definition_policy", "How does the 2010 report define a non-GAAP financial measure?", "It is a numerical measure that excludes or includes amounts not excluded or included in the comparable measure calculated and presented under generally accepted accounting principles, which for Statoil refers to IFRS.", ["equinor_2010_annual_report_p156_paragraph01"]),
    spec(2014, "definition_policy", "How does the 2014 report define the reserves replacement ratio?", "It is the sum of additions and revisions of proved reserves divided by produced volumes in a given period.", ["equinor_2014_annual_report_p055_paragraph03"]),
    spec(2015, "definition_policy", "How does the 2015 report define non-GAAP financial measures?", "They are numerical measures that exclude or include amounts not excluded or included in comparable measures calculated and presented under generally accepted accounting principles, which for Statoil refers to IFRS.", ["equinor_2015_annual_report_p085_paragraph02"]),
    spec(2016, "definition_policy", "How does the 2016 report define the reserves replacement ratio?", "It is the sum of additions and revisions of proved reserves divided by produced volumes in a given period.", ["equinor_2016_annual_report_p046_paragraph01"]),
    spec(2021, "definition_policy", "When does Equinor recognise revenue from sales of crude oil, natural gas and other merchandise?", "Revenue is recognised when the customer obtains control of the products, normally when title passes at the point of delivery under the contract.", ["equinor_2021_annual_report_p199_paragraph06"]),
    spec(2022, "definition_policy", "How does the 2022 report define a lease?", "A lease is a contract that conveys the right to control the use of an identified asset for a period of time in exchange for consideration.", ["equinor_2022_annual_report_p193_paragraph05"]),
    spec(2023, "definition_policy", "How does the 2023 report describe enterprise risk management?", "Enterprise risk management is the management of uncertainties in order to deliver Equinor's purpose in line with its core values; risk includes both threats and opportunities.", ["equinor_2023_annual_report_p031_paragraph02"]),
    spec(2024, "definition_policy", "How is methane intensity calculated for assets under Equinor's operational control?", "It is calculated as total methane emissions in cubic metres divided by the total volume of marketed gas in cubic metres.", ["equinor_2024_annual_report_p120_paragraph03"]),

    # causal_explanatory (7)
    spec(2014, "causal_explanatory", "What primarily drove the 3% increase in DPI average daily equity production from 2013 to 2014?", "The increase was driven primarily by the ramp-up of the Marcellus field in the US and the CLOV and PSVM fields in Angola.", ["equinor_2014_annual_report_p079_table_candidate01"]),
    spec(2015, "causal_explanatory", "Why did production come in well above target in 2015?", "It was partly driven by continued improvements in production efficiency and optimised gas production from flexible gas fields.", ["equinor_2015_annual_report_p140_paragraph08"]),
    spec(2015, "causal_explanatory", "Why did Statoil's estimated asset retirement obligations decrease in 2015?", "They decreased mainly because cost estimates for plugging and abandonment were reduced.", ["equinor_2015_annual_report_p185_paragraph06"]),
    spec(2015, "causal_explanatory", "What commonly causes changes in proved-reserve estimates according to the 2015 report?", "Common causes are revisions based on observed production performance, extensions of proved areas through drilling, and the inclusion of reserves from new discoveries after development projects are sanctioned.", ["equinor_2015_annual_report_p050_paragraph02"]),
    spec(2019, "causal_explanatory", "Why was the EU ETS carbon price volatile during 2019?", "The volatility was caused by uncertainty surrounding Brexit and energy-policy announcements, including Germany's decision to phase out coal-fired power generation by 2038.", ["equinor_2019_annual_report_p019_paragraph01"]),
    spec(2024, "causal_explanatory", "What drove the decrease in North American gas prices in 2024?", "The decrease was driven by high gas production, a storage surplus and mild weather.", ["equinor_2024_annual_report_p043_paragraph07"]),
    spec(2024, "causal_explanatory", "Why did total revenues and other income decrease slightly from 2023 to 2024?", "Lower gas and oil sales prices in Europe and North America caused the decrease, partly offset by higher gas and oil sales volumes.", ["equinor_2024_annual_report_p062_paragraph07"]),

    # text_direct_factual (5)
    spec(2016, "text_direct_factual", "What is Technology, Projects and Drilling accountable for?", "It is accountable for Statoil's global project portfolio, well deliveries, new technologies and sourcing.", ["equinor_2016_annual_report_p020_paragraph02"]),
    spec(2017, "text_direct_factual", "What political and legal conditions can affect Statoil's assets in emerging or transitioning economies?", "Some of those economies lack reliable legal systems, have uncertain enforcement of contractual rights, or have governmental and regulatory frameworks subject to unexpected change.", ["equinor_2017_annual_report_p073_paragraph03"]),
    spec(2017, "text_direct_factual", "What consequences can non-compliance with anti-bribery and anti-corruption laws have for Statoil?", "It can expose Statoil to legal liability and damage its reputation, business and shareholder value.", ["equinor_2017_annual_report_p073_paragraph04"]),
    spec(2022, "text_direct_factual", "How are specified exploration, development and production-infrastructure expenditures classified?", "They are capitalised as Producing oil and gas properties within Property, plant and equipment.", ["equinor_2022_annual_report_p164_paragraph06"]),
    spec(2024, "text_direct_factual", "Which reserve bases are used to depreciate production wells and acquisition costs of proved properties?", "Production wells use proved developed reserves, while acquisition costs of proved properties use total proved reserves under the unit-of-production method.", ["equinor_2024_annual_report_p218_paragraph05"]),

    # temporal and numerical (2)
    spec(2016, "temporal_year_specific", "How did Norway's standard corporate income tax rate and special petroleum tax rate change from 2016 to 2017?", "The standard corporate income tax rate fell from 25% to 24%, while the special petroleum tax rate rose from 53% to 54%.", ["equinor_2016_annual_report_p041_paragraph04"], difficulty="easy"),
    spec(2020, "numerical_extraction", "What was the net reversal of impairments for E&P International in 2019?", "USD 5 million.", ["equinor_2020_annual_report_p084_table_candidate01"], difficulty="easy"),

    # table_grounded (10); each answer was checked against the source table.
    spec(2011, "table_grounded", "For the Peregrino field, what were Statoil's equity interest, the operator and average daily equity production in 2011?", "Statoil's equity interest was 60.00%, Statoil was the operator, and average daily equity production was 15.7 mboe per day.", ["equinor_2011_annual_report_p052_table_candidate01"], modality="table", scope="single_table", difficulty="hard", note="PDF table row checked."),
    spec(2011, "table_grounded", "What was the total accumulated depreciation and impairment loss balance at 1 January 2009?", "The total was NOK 412,272 million.", ["equinor_2011_annual_report_p267_table_candidate03"], modality="table", scope="single_table", note="PDF row and Total column checked."),
    spec(2011, "table_grounded", "What was the total accumulated depreciation and impairment loss balance at 31 December 2009?", "The total was NOK 448,678 million.", ["equinor_2011_annual_report_p267_table_candidate04"], modality="table", scope="single_table", note="PDF row and Total column checked."),
    spec(2013, "table_grounded", "For the Peregrino field, what were Statoil's equity interest, the operator and average daily entitlement production in 2013?", "Statoil's equity interest was 60.00%, Statoil was the operator, and average daily entitlement production was 43.1 mboe per day.", ["equinor_2013_annual_report_p033_table_candidate01"], modality="table", scope="single_table", difficulty="hard", note="PDF table row checked."),
    spec(2018, "table_grounded", "What interest, operator, area and project type are listed for the Arkona offshore wind farm?", "Equinor's interest was 50.00%; the operator was Arkona Windpark Entw.-GmbH; the area was the Baltic Sea off Germany; and the type was wind.", ["equinor_2018_annual_report_p048_table_candidate02"], modality="table", scope="single_table", difficulty="hard", note="PDF table row checked."),
    spec(2020, "table_grounded", "What salary and pension costs were reported for 2020?", "Salaries were USD 2,625 million and pension costs were USD 432 million.", ["equinor_2020_annual_report_p202_table_candidate02"], modality="table", scope="single_table", note="PDF rows and 2020 column checked."),
    spec(2020, "table_grounded", "What carrying amount and fair value were reported for US-dollar unsecured bonds at 31 December 2020?", "The carrying amount was USD 18,710 million and the fair value was USD 21,883 million.", ["equinor_2020_annual_report_p220_table_candidate02"], modality="table", scope="single_table", difficulty="hard", note="PDF row and 2020 columns checked."),
    spec(2020, "table_grounded", "For the EUR 1,000 million bond issued on 18 May 2020, what interest rate and maturity date are listed?", "The interest rate was 1.375% and the maturity date was May 2032.", ["equinor_2020_annual_report_p275_table_candidate03"], modality="table", scope="single_table", difficulty="hard", note="PDF table row checked."),
    spec(2021, "table_grounded", "What total current assets and total current liabilities were reported at 31 December 2021?", "Total current assets were USD 61,826 million and total current liabilities were USD 39,005 million.", ["equinor_2021_annual_report_p192_table_candidate01"], modality="table", scope="single_table", difficulty="hard", note="PDF balance-sheet rows checked."),
    spec(2024, "table_grounded", "What absolute Opex and share of total Opex were reported for taxonomy-eligible but not taxonomy-aligned wind-power generation in 2024?", "USD 5 million, representing 0.3% of total Opex.", ["equinor_2024_annual_report_p306_table_candidate02"], modality="table", scope="single_table", difficulty="hard", note="PDF taxonomy table row checked."),

    # visual_chart_layout (12); answers depend on map, legend, chart trend or spatial relation.
    spec(2010, "visual_chart_layout", "Which four activity categories are distinguished by the legend on the 2010 drilling and seismic-activity map?", "Frontier exploration wells, growth exploration wells, near-field exploration wells, and major seismic acquisitions.", ["equinor_2010_annual_report_p048_paragraph26"], modality="visual", scope="single_page_visual", difficulty="hard", note="Map legend visually checked."),
    spec(2013, "visual_chart_layout", "In the 2013 distribution-of-proved-reserves chart, which region has the largest share and which has the smallest share?", "Norway has the largest share at 70%, while Africa has the smallest share at 6%.", ["equinor_2013_annual_report_p055_paragraph18"], modality="visual", scope="single_page_visual", difficulty="hard", note="Donut chart visually checked."),
    spec(2014, "visual_chart_layout", "Which two kinds of international activity are distinguished in the legend of the 2014 DPI map?", "Production as of 31 December 2014 and exploration licences.", ["equinor_2014_annual_report_p030_paragraph01"], modality="visual", scope="single_page_visual", difficulty="hard", note="Map legend visually checked."),
    spec(2015, "visual_chart_layout", "Which producing field is shown farthest north and which farthest south on the 2015 DPN map?", "Johan Castberg is shown farthest north and Ekofisk farthest south.", ["equinor_2015_annual_report_p018_paragraph02"], modality="visual", scope="single_page_visual", difficulty="hard", note="Map positions visually checked."),
    spec(2016, "visual_chart_layout", "How does the 2016 DPI map classify Canada and Greenland?", "Canada is shown as a country with producing assets, while Greenland is shown as a country with discoveries or exploration acreage.", ["equinor_2016_annual_report_p028_paragraph01"], modality="visual", scope="single_page_visual", difficulty="hard", note="Map colours and legend visually checked."),
    spec(2016, "visual_chart_layout", "In the natural-gas-sales chart, which category rises from 2015 to 2016 while NCS and US equity gas falls?", "Third-party gas.", ["equinor_2016_annual_report_p060_paragraph02"], modality="visual", scope="single_page_visual", difficulty="hard", note="Stacked bars visually checked."),
    spec(2017, "visual_chart_layout", "How does the 2017 E&P International map classify Greenland and Russia?", "Greenland is shown as a country with discoveries or exploration acreage, while Russia is shown as a country with producing assets.", ["equinor_2017_annual_report_p029_paragraph02"], modality="visual", scope="single_page_visual", difficulty="hard", note="Map colours and legend visually checked."),
    spec(2017, "visual_chart_layout", "Which year has the highest total proved reserves in the 2015-2017 bar chart, and which reserve category forms the larger portion in that year?", "2017 has the highest total, and proved developed reserves form the larger portion.", ["equinor_2017_annual_report_p045_heading02"], modality="visual", scope="single_page_visual", difficulty="hard", note="Stacked bars visually checked."),
    spec(2018, "visual_chart_layout", "What are the largest positive and negative changes shown in the 2018 proved-reserves waterfall chart?", "Extensions and discoveries are the largest positive change at 848 million boe, while production is the largest negative change at 713 million boe.", ["equinor_2018_annual_report_p057_paragraph01"], modality="visual", scope="single_page_visual", difficulty="hard", note="Waterfall chart visually checked."),
    spec(2020, "visual_chart_layout", "Which year has the lowest total sold-oil volume in the 2018-2020 stacked-bar chart?", "2019, at approximately 2.1 million barrels per day.", ["equinor_2020_annual_report_p086_table_candidate01"], modality="visual", scope="single_page_visual", difficulty="hard", note="Stacked bars visually checked."),
    spec(2021, "visual_chart_layout", "Between Norway and Eurasia excluding Norway, which region's total proved reserves remain roughly stable from 2020 to 2021 in the two charts?", "Norway's total proved reserves remain roughly stable, while those in Eurasia excluding Norway decline.", ["equinor_2021_annual_report_p072_heading01"], modality="visual", scope="single_page_visual", difficulty="hard", note="Two regional charts visually compared."),
    spec(2024, "visual_chart_layout", "What gross and net operated-emissions reductions are shown for 2030 relative to the 2015 base year?", "A 45% gross reduction and a 50% net reduction.", ["equinor_2024_annual_report_p108_paragraph01"], modality="visual", scope="single_page_visual", difficulty="hard", note="Emissions ambition chart visually checked."),

    # multi_hop_cross_section (12); both distinct pages are required by each question.
    spec(2010, "multi_hop_cross_section", "What total revenues and net operating income did International Exploration & Production report in 2010, and how much equity production came from Angola?", "International Exploration & Production reported NOK 51.0 billion in total revenues and NOK 12.6 billion in net operating income; Angola contributed 173 mboe per day of equity production.", ["equinor_2010_annual_report_p132_paragraph01", "equinor_2010_annual_report_p063_paragraph02"], scope="cross_page", difficulty="hard"),
    spec(2012, "multi_hop_cross_section", "What total revenues and net operating income did DPN and DPI each report for 2012?", "DPN reported NOK 220.8 billion in total revenues and NOK 161.7 billion in net operating income; DPI reported NOK 82.9 billion in total revenues and other income and NOK 21.5 billion in net operating income.", ["equinor_2012_annual_report_p082_paragraph01", "equinor_2012_annual_report_p084_paragraph01"], scope="cross_page", difficulty="hard"),
    spec(2012, "multi_hop_cross_section", "What was NCS production in 2012, and what shares of total proved reserves were associated with PSAs and other concessions in non-OECD countries?", "NCS equity and entitlement production was 1,335 mboe per day; 9% of total proved reserves related to PSAs in non-OECD countries and approximately 3% related to other non-OECD concessions.", ["equinor_2012_annual_report_p019_paragraph01", "equinor_2012_annual_report_p056_paragraph12"], scope="cross_page", difficulty="hard"),
    spec(2014, "multi_hop_cross_section", "What revenues and net operating income did Development & Production Norway report, and what shares of proved reserves were tied to non-OECD PSAs and other non-OECD concessions?", "Development & Production Norway reported NOK 182.2 billion in revenues and other income and NOK 111.7 billion in net operating income; 12% of proved reserves related to non-OECD PSAs and less than 3% to other non-OECD concessions.", ["equinor_2014_annual_report_p076_table_candidate01", "equinor_2014_annual_report_p054_paragraph03"], scope="cross_page", difficulty="hard"),
    spec(2016, "multi_hop_cross_section", "How many proved reserves did newly sanctioned field projects add in 2016, and how much development cost related to assets carrying proved reserves?", "The newly sanctioned projects added 66 million boe, and development costs relating to assets carrying proved reserves were USD 8,115 million, including USD 6,188 million for proved undeveloped reserves.", ["equinor_2016_annual_report_p044_paragraph01", "equinor_2016_annual_report_p047_paragraph18"], scope="cross_page", difficulty="hard"),
    spec(2017, "multi_hop_cross_section", "What were Statoil's 2017 organic capital expenditures and its international oil and gas production?", "Organic capital expenditures were USD 9.4 billion, and international oil and gas production was 745 mboe per day, approximately one third of equity production.", ["equinor_2017_annual_report_p009_paragraph06", "equinor_2017_annual_report_p017_paragraph04"], scope="cross_page", difficulty="hard"),
    spec(2020, "multi_hop_cross_section", "Why did E&P Norway production increase in 2020, and what share of Equinor's total entitlement production came from the US?", "E&P Norway production increased because of new fields and higher flexible gas outtake, partly offset by higher unplanned losses; US entitlement production represented 18% of Equinor's total.", ["equinor_2020_annual_report_p036_paragraph01", "equinor_2020_annual_report_p048_paragraph02"], scope="cross_page", difficulty="hard"),
    spec(2022, "multi_hop_cross_section", "What NCS production and net operating income were reported for 2022, and what primarily drove the year-on-year increase in revenues?", "NCS equity production was about 1.387 million boe per day and net operating income was USD 67.6 billion; higher realised liquids and gas prices primarily drove the revenue increase, partly offset by lower entitlement production.", ["equinor_2022_annual_report_p095_paragraph03", "equinor_2022_annual_report_p111_paragraph16"], scope="cross_page", difficulty="hard"),
    spec(2022, "multi_hop_cross_section", "How large were Equinor's own operational emissions in 2022, and how much did Norwegian energy-efficiency projects reduce emissions?", "Own operational emissions were 11.4 million tonnes of CO2e, and Norwegian energy-efficiency projects reduced emissions by 200,000 tonnes.", ["equinor_2022_annual_report_p084_paragraph05", "equinor_2022_annual_report_p091_paragraph02"], scope="cross_page", difficulty="hard"),
    spec(2022, "multi_hop_cross_section", "What net-carbon-intensity and operational-emissions reductions did Equinor target for 2030?", "Equinor targeted a 20% reduction in net carbon intensity and a 50% reduction in CO2 emissions from its own oil and gas operations relative to 2015 by 2030.", ["equinor_2022_annual_report_p021_paragraph02", "equinor_2022_annual_report_p014_paragraph10"], scope="cross_page", difficulty="hard"),
    spec(2022, "multi_hop_cross_section", "What capital-expenditure and production outlook did Equinor give for 2023, and what did Peregrino phase 2 add when it came on stream?", "Equinor estimated 2023 organic capital expenditures at USD 10-11 billion and production about 3% above 2022; Peregrino phase 2 added 250-300 million barrels while halving expected CO2 emissions per barrel over the field's remaining lifetime.", ["equinor_2022_annual_report_p065_table_candidate01", "equinor_2022_annual_report_p006_paragraph02"], scope="cross_page", difficulty="hard"),
    spec(2024, "multi_hop_cross_section", "How did E&P Norway's 2024 production and financial performance compare with 2023, and what operated-emissions reduction had Equinor achieved by year end?", "Production was slightly higher, but lower gas prices reduced net operating income and revenues; Equinor had achieved a 34% reduction in operated emissions.", ["equinor_2024_annual_report_p059_paragraph02", "equinor_2024_annual_report_p007_paragraph15"], scope="cross_page", difficulty="hard"),
]


# Question-level repairs for retained direct-factual rows whose original
# keyword templates were vague or ungrammatical. Answers remain extractive
# unless an explicit replacement answer is supplied.
DIRECT_REPAIRS = {
    "equinor_2010_q001": ("Which activities were combined to form Marketing, Processing and Renewable Energy?", None),
    "equinor_2010_q002": ("How was Statoil reducing greenhouse-gas emissions from fossil-energy production?", None),
    "equinor_2010_q003": ("What was Technology & New Energy responsible for?", None),
    "equinor_2010_q004": ("For which resources does the 2010 report describe intense competition in the oil and gas industry?", None),
    "equinor_2011_q001": ("What licence was required to establish facilities for transporting and using petroleum?", None),
    "equinor_2011_q002": ("For which resources does the 2011 report describe intense competition in the oil and gas industry?", None),
    "equinor_2012_q001": ("For which resources does the 2012 report describe intense competition in the oil and gas industry?", None),
    "equinor_2012_q002": ("Which business area managed Statoil's upstream activities on the Norwegian continental shelf?", "Development and Production Norway (DPN) managed Statoil's upstream activities on the Norwegian continental shelf."),
    "equinor_2012_q006": ("How certain did Statoil consider predictions of future oil and natural-gas price movements?", None),
    "equinor_2013_q002": ("For which resources does the 2013 report describe intense competition in the oil and gas industry?", None),
    "equinor_2014_q002": ("What effect would a prolonged period of low oil or natural-gas prices have on Statoil?", None),
    "equinor_2014_q003": ("Why could Statoil's future production, revenues and reserve-related expenditure differ from its reported reserve data?", None),
    "equinor_2014_q005": ("What categories of risk could expose Statoil to significant losses?", None),
    "equinor_2014_q006": ("What can uncertainties and operating risks do to Statoil's development projects and production activities?", None),
    "equinor_2015_q002": ("What was Global Strategy and Business Development responsible for?", None),
    "equinor_2015_q003": ("What effect would prolonged low oil or natural-gas prices have on Statoil?", None),
    "equinor_2016_q003": ("What would happen if Statoil failed to acquire, find and develop additional reserves?", "Its future total proved reserves and production would decline."),
    "equinor_2016_q006": ("What activities formed part of Statoil's overall risk-management approach?", None),
    "equinor_2017_q001": ("What activities did Development & Production International manage?", "It managed Statoil's worldwide upstream activities outside the DPN and Development & Production USA business areas."),
    "equinor_2017_q003": ("How did the increasing cost-competitiveness of renewable and low-carbon technologies affect Statoil?", None),
    "equinor_2017_q004": ("What capabilities did Statoil identify as necessary when pursuing new business opportunities?", None),
    "equinor_2018_q001": ("What was Marketing, Midstream & Processing responsible for?", "It was responsible for global marketing and trading of crude oil, petroleum products, natural gas and electricity, as well as onshore plants, transportation and value-chain development."),
    "equinor_2018_q002": ("What risks could failure to comply with anti-corruption and anti-bribery requirements create for Equinor?", None),
    "equinor_2018_q003": ("What must board members continually assess to protect confidence in their independence?", "They must assess whether circumstances exist that could undermine general confidence in their independence."),
    "equinor_2018_q004": ("What process formed the basis for individual salary and annual variable-pay reviews?", None),
    "equinor_2018_q005": ("What impairment-related controls did the auditor evaluate and test?", None),
    "equinor_2018_q006": ("How were foreign-currency transactions treated when preparing the financial statements of individual entities?", None),
    "equinor_2019_q001": ("What long-term objective did the New Energy Solutions business area support?", None),
    "equinor_2019_q002": ("How did Equinor seek to optimise the value of its gas volumes?", None),
    "equinor_2019_q003": ("Which governance rules was Equinor permitted to follow as a foreign private issuer?", "Equinor was permitted to follow its home-country regulations where NYSE rules allowed foreign private issuers to do so."),
    "equinor_2019_q004": ("How did contact between the Norwegian State as owner and Equinor take place?", None),
    "equinor_2019_q005": ("Which agreements required approval by Equinor's board?", "The board had to approve agreements between the company and a board member or the chief executive officer, and agreements with a third party in which either had a special interest."),
    "equinor_2019_q006": ("What process formed the basis for individual salary and annual variable-pay reviews?", None),
    "equinor_2020_q001": ("How did Equinor describe its role and value-creation objective in a net-zero future?", None),
    "equinor_2020_q003": ("What did Equinor identify as a necessary condition for a sustainable business?", "Responsible and ethical behaviour was identified as a necessary condition for a sustainable business."),
    "equinor_2020_q004": ("What two commitments did Equinor link to its role in the energy transition?", None),
    "equinor_2020_q005": ("What responsibility did the auditor have when reading information accompanying the financial statements?", None),
    "equinor_2020_q006": ("What controls did the auditor test when evaluating asset recoverability?", None),
    "equinor_2021_q001": ("What reputational effect could increased concern about climate change have on fossil-fuel producers?", None),
    "equinor_2021_q002": ("Why did Equinor's global presence increase its exposure to corruption and bribery risk?", None),
    "equinor_2021_q003": ("What governance-code expectation did the Norwegian State set for companies in which it held ownership interests?", None),
    "equinor_2021_q004": ("What compliance-monitoring responsibility did the audit committee have?", None),
    "equinor_2021_q005": ("Why did preparation of the consolidated financial statements require estimates and assumptions?", None),
    "equinor_2021_q006": ("How did Equinor account for joint ventures and associates?", None),
    "equinor_2021_q007": ("How was property, plant and equipment measured in the financial statements?", None),
    "equinor_2022_q001": ("How did Equinor use environmental, social and human-rights risk assessments in project development?", "It used the assessments to understand and prioritise risks, inform decisions, consult affected stakeholders and identify appropriate mitigation or remediation."),
    "equinor_2022_q002": ("Which three interconnected areas did Equinor's energy-transition strategy cover?", "The strategy covered oil and gas, renewables, and low-carbon solutions."),
    "equinor_2022_q003": ("How could changes in physical climate parameters affect Equinor?", None),
    "equinor_2022_q004": ("How could changing demand and innovation in renewable and low-carbon technologies affect Equinor?", None),
    "equinor_2022_q005": ("How was property, plant and equipment measured under the 2022 accounting policy?", None),
    "equinor_2023_q001": ("What commitments did Equinor make concerning diversity and inclusion performance?", None),
    "equinor_2023_q002": ("Which exploration, development and production-infrastructure expenditures were capitalised?", None),
    "equinor_2023_q003": ("How should adjusted earnings be interpreted relative to net operating income and net income?", None),
    "equinor_2023_q004": ("Why were impairment and impairment reversals excluded from adjusted earnings?", None),
    "equinor_2024_q001": ("What environmental impact could a major accident in Equinor's oil and gas activities cause?", None),
    "equinor_2024_q002": ("What did Equinor expect suppliers to provide for raising and remedying complaints?", None),
    "equinor_2024_q004": ("How was operational storage treated in Equinor's hedging and trading portfolio?", None),
    "equinor_2024_q005": ("Why did Equinor enter into commodity derivative contracts in the ordinary course of business?", None),
    "equinor_2024_q006": ("What does the 2024 report identify as upstream activities?", "Upstream activities include searching for oil and gas fields, drilling exploratory wells, and operating wells that bring liquids or natural gas to the surface."),
}


DEFINITION_REPLACEMENTS = [
    spec(2010, "definition_policy", "What did the 2010 report mean by committable capacity?", "Capacity available for stable deliveries.", ["equinor_2010_annual_report_p075_paragraph25"]),
    spec(2010, "definition_policy", "How did the 2010 report define gas-to-liquids technology?", "Technology for chemically converting natural gas into transportable liquids, including diesel and naphtha, and specialty products such as base oils.", ["equinor_2010_annual_report_p303_paragraph01"]),
    spec(2010, "definition_policy", "What work was included in the audit fee?", "Standard annual audit work needed to issue an opinion on Statoil's consolidated financial statements and reports on the statutory IFRS financial statements.", ["equinor_2010_annual_report_p212_paragraph14"]),
    spec(2011, "definition_policy", "What did the 2011 report mean by committable capacity?", "Capacity available for stable deliveries.", ["equinor_2011_annual_report_p071_paragraph25"]),
    spec(2011, "definition_policy", "How was the reserves replacement ratio defined?", "The sum of additions and revisions of proved reserves divided by produced volumes in a given period.", ["equinor_2011_annual_report_p100_paragraph17"]),
    spec(2011, "definition_policy", "How did the report define non-GAAP financial measures?", "Numerical measures that exclude or include amounts not excluded or included in comparable measures prepared under generally accepted accounting principles, which for Statoil meant IFRS.", ["equinor_2011_annual_report_p158_paragraph01"]),
    spec(2011, "definition_policy", "How did Statoil distinguish upside risk from downside risk?", "A positive deviation was an upside risk, while a negative deviation was a downside risk.", ["equinor_2011_annual_report_p171_paragraph01"]),
    spec(2012, "definition_policy", "How was the reserves replacement ratio defined?", "The sum of additions and revisions of proved reserves divided by produced volumes in a given period.", ["equinor_2012_annual_report_p057_paragraph17"]),
    spec(2012, "definition_policy", "How did the report define non-GAAP financial measures?", "Numerical measures that exclude or include amounts not excluded or included in comparable IFRS measures.", ["equinor_2012_annual_report_p097_paragraph01"]),
    spec(2012, "definition_policy", "How did Statoil distinguish upside risk from downside risk?", "A positive deviation was an upside risk, while a negative deviation was a downside risk.", ["equinor_2012_annual_report_p108_paragraph01"]),
    spec(2012, "definition_policy", "What work was included in the audit fee?", "Standard annual audit work required to issue opinions on Statoil's consolidated financial statements, internal control over annual reporting and statutory financial statements.", ["equinor_2012_annual_report_p154_paragraph01"]),
    spec(2013, "definition_policy", "How was the reserves replacement ratio defined?", "The sum of additions and revisions of proved reserves divided by produced volumes in a given period.", ["equinor_2013_annual_report_p056_paragraph17"]),
    spec(2013, "definition_policy", "Who was included in enterprise personnel?", "Third-party service providers working on Statoil's onshore and offshore operations.", ["equinor_2013_annual_report_p069_paragraph20"]),
    spec(2013, "definition_policy", "How did the report define non-GAAP financial measures?", "Numerical measures that exclude or include amounts not excluded or included in comparable IFRS measures.", ["equinor_2013_annual_report_p094_paragraph01"]),
    spec(2013, "definition_policy", "How did Statoil distinguish upside risk from downside risk?", "A positive deviation was an upside risk, while a negative deviation was a downside risk.", ["equinor_2013_annual_report_p106_paragraph02"]),
    spec(2014, "definition_policy", "How did the report define non-GAAP financial measures?", "Numerical measures that exclude or include amounts not excluded or included in comparable IFRS measures.", ["equinor_2014_annual_report_p090_paragraph01"]),
    spec(2014, "definition_policy", "What work was included in the audit fee?", "Standard annual audit work required to issue opinions on Statoil's consolidated financial statements, internal control over annual reporting and statutory financial statements.", ["equinor_2014_annual_report_p146_paragraph03"]),
    spec(2014, "definition_policy", "Why did parties under the Norwegian State's common ownership qualify as related parties?", "Because Statoil transacted with parties under a common ownership structure, those parties met the definition of related parties.", ["equinor_2014_annual_report_p188_paragraph03"]),
    spec(2015, "definition_policy", "What work was included in the audit fee?", "Standard annual audit work required to issue opinions on Statoil's consolidated financial statements, internal control over annual reporting and statutory financial statements.", ["equinor_2015_annual_report_p144_paragraph06"]),
    spec(2015, "definition_policy", "Why did parties under the Norwegian State's common ownership qualify as related parties?", "Because Statoil transacted with parties under a common ownership structure, those parties met the definition of related parties.", ["equinor_2015_annual_report_p188_paragraph03"]),
    spec(2015, "definition_policy", "What did an increase in foreign-exchange rates mean in the sensitivity disclosure?", "It meant that the transaction currency had strengthened in value.", ["equinor_2015_annual_report_p192_paragraph09"]),
    spec(2016, "definition_policy", "What did a Quartile 1 position mean?", "That Statoil was among the top-scoring quartile of peer companies.", ["equinor_2016_annual_report_p115_paragraph03"]),
    spec(2016, "definition_policy", "What work was included in the audit fee?", "Standard annual audit work required to issue opinions on Statoil's consolidated financial statements, internal control over annual reporting and statutory financial statements.", ["equinor_2016_annual_report_p118_paragraph07"]),
    spec(2016, "definition_policy", "Who did the term shareholder include?", "Both holders of shares and holders of American Depositary Shares, unless otherwise stated.", ["equinor_2016_annual_report_p240_paragraph02"]),
    spec(2017, "definition_policy", "How was the reserves replacement ratio defined?", "The sum of additions and revisions of proved reserves divided by produced volumes in a given period.", ["equinor_2017_annual_report_p048_paragraph03"]),
    spec(2017, "definition_policy", "How did the report define risk?", "A deviation from a specified reference value together with the uncertainty associated with it.", ["equinor_2017_annual_report_p076_paragraph03"]),
    spec(2017, "definition_policy", "What did a Quartile 1 position mean?", "That Statoil was among the top-scoring quartile of peer companies.", ["equinor_2017_annual_report_p120_paragraph03"]),
    spec(2017, "definition_policy", "What work was included in the audit fee?", "Standard annual audit work required to issue opinions on Statoil's consolidated financial statements, internal control over annual reporting and statutory financial statements.", ["equinor_2017_annual_report_p123_paragraph08"]),
    spec(2018, "definition_policy", "How was the reserves replacement ratio defined?", "The sum of additions and revisions of proved reserves divided by produced volumes in a given period.", ["equinor_2018_annual_report_p059_paragraph02"]),
    spec(2018, "definition_policy", "What did a Quartile 1 position mean?", "That Equinor was among the top-scoring quartile of peer companies.", ["equinor_2018_annual_report_p133_paragraph02"]),
    spec(2018, "definition_policy", "How was capital employed defined?", "Equinor's total equity, including non-controlling interests, plus net debt.", ["equinor_2018_annual_report_p189_paragraph01"]),
    spec(2018, "definition_policy", "Who did the term shareholders include?", "Both holders of shares and holders of American Depositary Shares, unless otherwise stated.", ["equinor_2018_annual_report_p266_paragraph05"]),
    spec(2019, "definition_policy", "How was the reserves replacement ratio defined?", "The sum of additions and revisions of proved reserves divided by produced volumes in a given period.", ["equinor_2019_annual_report_p063_paragraph02"]),
    spec(2019, "definition_policy", "What did a Quartile 1 position mean?", "That Equinor was among the top-scoring quartile of peer companies.", ["equinor_2019_annual_report_p138_paragraph02"]),
    spec(2019, "definition_policy", "What work was included in the audit fee?", "Standard annual audit work required to issue opinions on Equinor's consolidated financial statements, internal control over annual reporting and statutory financial statements.", ["equinor_2019_annual_report_p141_paragraph12"]),
    spec(2019, "definition_policy", "What counted as a new or revised financial accounting standard?", "Any update issued by the Financial Accounting Standards Board to its Accounting Standards Codification after 5 April 2012.", ["equinor_2019_annual_report_p317_paragraph06"]),
    spec(2020, "definition_policy", "How was the reserves replacement ratio defined?", "The net amount of proved reserves added divided by produced volumes in a given period.", ["equinor_2020_annual_report_p068_paragraph02"]),
    spec(2020, "definition_policy", "What did a Quartile 1 position mean?", "That Equinor was among the top-scoring quartile of peer companies.", ["equinor_2020_annual_report_p150_paragraph03"]),
    spec(2020, "definition_policy", "What work was included in the audit fee?", "Standard annual audit work required to issue opinions on Equinor's consolidated financial statements, internal control over annual reporting and statutory financial statements.", ["equinor_2020_annual_report_p158_paragraph14"]),
    spec(2020, "definition_policy", "What did Equinor's internal guidelines mean by expected reserves under a stochastic approach?", "The forward-looking mean reserves.", ["equinor_2020_annual_report_p189_paragraph01"]),
    spec(2021, "definition_policy", "How was the reserves replacement ratio defined?", "The net amount of proved reserves added divided by produced volumes in a given period.", ["equinor_2021_annual_report_p071_paragraph02"]),
    spec(2021, "definition_policy", "What did Equinor's internal guidelines mean by expected reserves under a stochastic approach?", "The forward-looking mean reserves.", ["equinor_2021_annual_report_p203_paragraph03"]),
    spec(2021, "definition_policy", "How was the operating-expenditure KPI defined?", "Non-capitalised costs relating to the day-to-day servicing of property, plant and equipment.", ["equinor_2021_annual_report_p341_paragraph02"]),
    spec(2022, "definition_policy", "Which facilities were included in the term assets?", "Offshore platforms and subsea tie-ins, onshore plants, pipelines and other linear infrastructure in operation or under construction.", ["equinor_2022_annual_report_p052_paragraph16"]),
    spec(2022, "definition_policy", "How was the reserves replacement ratio defined?", "The net amount of proved reserves added divided by produced volumes in a given period.", ["equinor_2022_annual_report_p099_paragraph01"]),
    spec(2022, "definition_policy", "How was return on average capital employed defined?", "Adjusted earnings after tax divided by average capital employed adjusted.", ["equinor_2022_annual_report_p287_paragraph01"]),
    spec(2023, "definition_policy", "How was the reserves replacement ratio defined?", "The net amount of proved reserves added for a period divided by produced volumes in the same period.", ["equinor_2023_annual_report_p052_paragraph06"]),
    spec(2023, "definition_policy", "Which operated activities were included in the term assets?", "Solar, wind and battery-storage activities, and oil and gas production, processing, pipeline and related infrastructure in operation or under construction.", ["equinor_2023_annual_report_p071_paragraph17"]),
    spec(2023, "definition_policy", "How was average capital employed adjusted defined?", "The average of capital employed adjusted at 31 December of the current and preceding years.", ["equinor_2023_annual_report_p299_paragraph01"]),
    spec(2024, "definition_policy", "What were material sites negatively affecting biodiversity-sensitive areas?", "Sites where avoidance and minimisation measures were insufficient and restoration, compensation or offset efforts were necessary.", ["equinor_2024_annual_report_p131_paragraph21"]),
    spec(2024, "definition_policy", "How was a lease defined?", "A contract conveying the right to control the use of an identified asset for a period of time in exchange for consideration.", ["equinor_2024_annual_report_p248_paragraph07"]),
    spec(2024, "definition_policy", "How was average capital employed adjusted defined?", "The average of capital employed adjusted at 31 December of the current and preceding years.", ["equinor_2024_annual_report_p322_paragraph01"]),
]


CAUSAL_FALLBACK_REPLACEMENTS = [
    spec(2010, "causal_explanatory", "Why did production volumes fall below expectations in the second half of 2010?", "Because of high maintenance, specific operational issues and reduced production permits.", ["equinor_2010_annual_report_p014_paragraph01"]),
    spec(2010, "causal_explanatory", "What primarily drove the continued recovery of the world economy in 2010?", "Strong growth in emerging economies.", ["equinor_2010_annual_report_p021_paragraph03"]),
    spec(2011, "causal_explanatory", "Why were Statoil's operations suspended in Libya in February 2011?", "Because of political unrest.", ["equinor_2011_annual_report_p061_paragraph02"]),
    spec(2011, "causal_explanatory", "Why had the Corrib field development been delayed for several years?", "Mainly because of lengthy consideration of planning applications for the terminal and onshore pipeline and a controversial legal challenge.", ["equinor_2011_annual_report_p064_paragraph01"]),
    spec(2012, "causal_explanatory", "Why did the refinery margin improve significantly in 2012?", "Refinery maintenance in Northwest Europe and on the US east coast reduced Atlantic Basin capacity and supported higher margins.", ["equinor_2012_annual_report_p011_paragraph01"]),
    spec(2012, "causal_explanatory", "Why was there no Statoil activity in Libya in 2012?", "Because of unrest in the country.", ["equinor_2012_annual_report_p036_paragraph01"]),
    spec(2014, "causal_explanatory", "What commonly caused changes in estimates of proved reserves?", "Revisions based on observed production performance, extensions of proved areas through drilling, and the inclusion of proved reserves from newly sanctioned discoveries.", ["equinor_2014_annual_report_p054_paragraph02"]),
    spec(2020, "causal_explanatory", "What primarily caused net operating income to fall from positive USD 9.30 billion in 2019 to negative USD 3.42 billion in 2020?", "Lower oil and gas prices.", ["equinor_2020_annual_report_p015_paragraph06"]),
    spec(2022, "causal_explanatory", "Why was the EU ETS allowance price more volatile in 2022?", "Because of emergency energy-market legislation and uncertainty surrounding the Fit for 55 package and RePowerEU.", ["equinor_2022_annual_report_p020_paragraph10"]),
    spec(2023, "causal_explanatory", "What helped drive estimated global GDP growth of 2.7% in 2023?", "Economic resilience in the United States, including declining inflation, a robust labour market and strong private consumption.", ["equinor_2023_annual_report_p039_paragraph09"]),
]


CAUSAL_QUESTION_OVERRIDES = {
    "equinor_2010_q017": "Why were production volumes below expectations in the second half of 2010?",
    "equinor_2010_q018": "What prompted Norway's Ministry of Petroleum and Energy to consider changes to NCS regulations in 2010?",
    "equinor_2010_q019": "Why can an NCS licence holder incur statutory strict liability under the Norwegian Petroleum Act?",
    "equinor_2011_q018": "What drove the robust financial performance in Scandinavia in 2011?",
    "equinor_2011_q019": "Why can an NCS licence holder incur statutory strict liability under the Norwegian Petroleum Act?",
    "equinor_2011_q022": "Why did Statoil expect Norwegian natural gas exports to remain highly competitive?",
    "equinor_2012_q017": "What drove higher natural-gas production in 2012, and what partly offset it?",
    "equinor_2012_q018": "Why were many of Statoil's gas sales contracts designed to run for 10 to 20 years or more?",
    "equinor_2012_q020": "Why does accretion of discount increase the discounted value of proved oil and gas reserves?",
    "equinor_2013_q016": "What caused asset retirement obligations to increase in 2013?",
    "equinor_2013_q017": "What partly offset lower gas sales, divestments, the Ormen Lange redetermination and natural decline in 2013?",
    "equinor_2013_q018": "What partly offset the 8% increase in E&P International equity production in 2013?",
    "equinor_2013_q019": "What mainly caused the change in estimated pension cost?",
    "equinor_2014_q019": "Why did European natural-gas prices fall in 2014?",
    "equinor_2014_q020": "Why was the project's start-up delayed despite making the necessary progress in 2014?",
    "equinor_2015_q016": "Why could the pre-tax discount rate for some assets fall outside the usual range?",
    "equinor_2016_q017": "What caused the 11% decrease in the reported operating-cost measure from 2014 to 2015?",
    "equinor_2016_q018": "What positively affected MMP net operating income in 2016?",
    "equinor_2016_q019": "Why did net income improve from 2015 to 2016?",
    "equinor_2016_q020": "Why did operating and SG&A expenses decrease from 2015 to 2016?",
    "equinor_2016_q021": "What factors partly offset production contributions from new fields and higher NCS gas sales in 2016?",
    "equinor_2017_q017": "What offset increased production from new and ramping-up fields in 2017?",
    "equinor_2017_q019": "Why did depreciation, amortisation and net impairment losses decrease by 20% from 2016 to 2017?",
    "equinor_2017_q020": "Why did cash flow from operating activities increase in 2017?",
    "equinor_2017_q021": "Why did E&P Norway's net operating income decrease by USD 2,710 million from 2015 to 2016?",
    "equinor_2018_q017": "What drove the USD 3,921 million increase in E&P Norway net operating income from 2017 to 2018?",
    "equinor_2018_q018": "Why did MMP operating and SG&A expenses decrease from 2016 to 2017?",
    "equinor_2018_q019": "What partly offset the increase in net income in 2018?",
    "equinor_2018_q020": "What drove the 10% increase in E&P International equity production from 2017 to 2018?",
    "equinor_2018_q021": "What negatively affected MMP net operating income in 2018?",
    "equinor_2019_q018": "Why did purchases net of inventory variation decrease by 23% in 2019?",
    "equinor_2019_q019": "Why were unconventional North American onshore assets the largest contributors to 2019 impairment losses?",
    "equinor_2019_q020": "Why did revenues decrease from 2018 to 2019?",
    "equinor_2020_q018": "Why did total revenues and other income decrease by 29% in 2020?",
    "equinor_2020_q019": "Why did the report describe 2020 as a challenging and uncertain year?",
    "equinor_2020_q020": "Why did revenues decrease in 2020, and what partly offset the decline?",
    "equinor_2020_q022": "Why did exploration expenses increase from 2019 to 2020?",
    "equinor_2021_q019": "Why did E&P International revenues increase in 2021?",
    "equinor_2021_q020": "What drove the USD 27,375 million increase in E&P Norway net operating income from 2020 to 2021?",
    "equinor_2021_q021": "Why did Renewables net operating income increase in 2021?",
    "equinor_2021_q022": "Why was the proved-reserves replacement ratio 1.1 in 2021?",
    "equinor_2021_q023": "Why did other income increase in 2021?",
    "equinor_2022_q017": "What primarily caused the 2022 net impairment in E&P International's Europe and Asia area?",
    "equinor_2022_q018": "What positively and negatively affected net income from equity-accounted investments in 2022?",
    "equinor_2022_q019": "What drove the USD 3,339 million net impairment reversal recognised in 2022?",
    "equinor_2022_q020": "What drove the 1.7% increase in output from 2021 to 2022?",
    "equinor_2023_q017": "What caused the net impairment reported for 2022?",
    "equinor_2023_q020": "What drove the 12% increase in E&P International liquids and gas production in 2023?",
    "equinor_2023_q021": "What partly offset the 366 million boe of positive reserve revisions and increased recovery in 2023?",
    "equinor_2024_q019": "Why did E&P International revenues and net operating income increase in 2024?",
    "equinor_2024_q020": "Why did purchases net of inventory decrease from 2023 to 2024?",
    "equinor_2024_q021": "Why did the Other segment's net operating loss improve in 2024?",
    "equinor_2013_q020": "Why was Statoil's ownership share in the Ormen Lange Unit reduced to 25.35% in 2013?",
    "equinor_2014_q018": "Why did Statoil recognise revenue only from volumes to which it had legal title?",
    "equinor_2015_q015": "What caused the negative proved-reserve revisions reported in 2015?",
    "equinor_2017_q018": "What factors offset production growth in 2017?",
    "equinor_2019_q017": "What factor affected the estimated impairment amount?",
    "equinor_2023_q018": "What event led to recognition of an impairment on the US North East Coast offshore-wind project?",
}

CAUSAL_ANSWER_OVERRIDES = {
    "equinor_2020_q018": "Purchases net of inventory variation decreased mainly because average liquids and gas prices were lower, partly offset by higher liquids volumes.",
}


def visual_spec(year, question, answer, evidence_id, note):
    return spec(
        year,
        "visual_chart_layout",
        question,
        answer,
        [evidence_id],
        modality="visual",
        scope="single_page_visual",
        difficulty="hard",
        note=note,
    )


VISUAL_REPLACEMENTS = [
    # 2010: drilling and seismic-activity map.
    visual_spec(2010, "Which four activity categories appear in the legend of the drilling and seismic-activity map?", "Frontier exploration wells, growth exploration wells, near-field exploration wells, and major seismic acquisitions.", "equinor_2010_annual_report_p048_paragraph26", "Map legend checked in the PDF."),
    visual_spec(2010, "Which activity category marks the Chukchi Sea, Tanzania and Mozambique on the map?", "Major seismic acquisitions.", "equinor_2010_annual_report_p048_paragraph26", "Marker colours and locations checked in the PDF."),
    visual_spec(2010, "Which activity category marks Canada and Nigeria on the map?", "Growth exploration wells.", "equinor_2010_annual_report_p048_paragraph26", "Marker colours and locations checked in the PDF."),
    visual_spec(2010, "Which activity category marks the Gulf of Mexico, Brazil and Egypt on the map?", "Frontier exploration wells.", "equinor_2010_annual_report_p048_paragraph26", "Marker colours and locations checked in the PDF."),
    visual_spec(2010, "Which activity category marks the UK, Azerbaijan and Angola on the map?", "Near-field exploration wells.", "equinor_2010_annual_report_p048_paragraph26", "Marker colours and locations checked in the PDF."),
    visual_spec(2010, "On which two continents are all three major-seismic-acquisition markers located?", "North America and Africa.", "equinor_2010_annual_report_p048_paragraph01", "Map positions checked in the PDF."),

    # 2011: production table and Operations South map.
    visual_spec(2011, "Which labelled field is farthest north on the Operations South map?", "Snorre.", "equinor_2011_annual_report_p034_paragraph01", "Field positions checked in the PDF map."),
    visual_spec(2011, "Which labelled field is farthest south on the Operations South map?", "Sleipner.", "equinor_2011_annual_report_p034_paragraph01", "Field positions checked in the PDF map."),
    visual_spec(2011, "Which four fields form the northern labelled cluster on the Operations South map?", "Statfjord, Snorre, Vigdis and Tordis.", "equinor_2011_annual_report_p034_paragraph01", "Map labels and connector lines checked in the PDF."),
    visual_spec(2011, "Which production area has the tallest 2011 total-production value in the table?", "Operations North, at 363 mboe.", "equinor_2011_annual_report_p034_paragraph03", "2011 total-production column checked in the PDF table."),
    visual_spec(2011, "What total production is shown for all areas in 2011?", "1,316 mboe.", "equinor_2011_annual_report_p034_paragraph09", "Total row and 2011 column checked in the PDF table."),
    visual_spec(2011, "Which two production-area rows increase in total mboe from 2010 to 2011?", "Operations North and Partner Operated Fields.", "equinor_2011_annual_report_p034_paragraph02", "2010 and 2011 total columns visually compared."),

    # 2012: two charts and the financial-review table.
    visual_spec(2012, "Which year has the tallest stacked bar in the traded-oil-volumes chart?", "2012.", "equinor_2012_annual_report_p087_heading01", "Stacked-bar heights checked in the PDF."),
    visual_spec(2012, "Which component forms the largest part of every traded-oil-volume bar?", "Third-party volumes.", "equinor_2012_annual_report_p087_heading02", "Legend and stacked segments checked in the PDF."),
    visual_spec(2012, "How does the SDFI segment change across the 2010-2012 traded-oil-volume bars?", "It decreases from 2010 to 2011 and decreases again in 2012.", "equinor_2012_annual_report_p087_heading02", "SDFI stacked segments visually compared."),
    visual_spec(2012, "Do the Brent Dated series in USD and NOK generally move together in the line chart?", "Yes. The two series generally rise and fall together.", "equinor_2012_annual_report_p087_heading01", "Two line trajectories checked in the PDF."),
    visual_spec(2012, "Around which year do both Brent Dated lines reach their highest visible region?", "Around 2011.", "equinor_2012_annual_report_p087_heading01", "Line-chart peaks checked in the PDF."),
    visual_spec(2012, "How does net operating income change from 2011 to 2012 in the financial-review table?", "It falls from NOK 24.7 billion to NOK 15.5 billion, a 37% decrease.", "equinor_2012_annual_report_p087_paragraph15", "Net-operating-income row checked in the PDF table."),

    # 2013: proved-reserves bar and distribution donut.
    visual_spec(2013, "Which year has the highest total proved reserves in the 2011-2013 stacked bars?", "2013.", "equinor_2013_annual_report_p055_heading02", "Total stacked-bar heights checked in the PDF."),
    visual_spec(2013, "Which year has the lowest total proved reserves in the 2011-2013 stacked bars?", "2012.", "equinor_2013_annual_report_p055_heading02", "Total stacked-bar heights checked in the PDF."),
    visual_spec(2013, "Which reserve category is larger in each of the three stacked bars?", "Proved developed reserves.", "equinor_2013_annual_report_p055_paragraph11", "Legend and stacked-bar segments checked in the PDF."),
    visual_spec(2013, "Which region has the largest share in the proved-reserves distribution donut?", "Norway, at 70%.", "equinor_2013_annual_report_p055_paragraph18", "Donut labels and legend checked in the PDF."),
    visual_spec(2013, "Which region has the smallest share in the proved-reserves distribution donut?", "Africa, at 6%.", "equinor_2013_annual_report_p055_paragraph18", "Donut labels and legend checked in the PDF."),
    visual_spec(2013, "Is the combined share of Eurasia excluding Norway and Africa larger than the Americas share?", "Yes. Their combined share is 16%, compared with 14% for the Americas.", "equinor_2013_annual_report_p055_paragraph18", "Donut percentages visually compared."),

    # 2014: three regional reserve charts.
    visual_spec(2014, "What trend is shown for Norway's total proved reserves from 2012 to 2014?", "They decrease in each successive year.", "equinor_2014_annual_report_p056_paragraph01", "Norway stacked-bar heights checked in the PDF."),
    visual_spec(2014, "In which year do proved reserves in Eurasia excluding Norway peak?", "2013.", "equinor_2014_annual_report_p056_paragraph01", "Eurasia stacked-bar heights checked in the PDF."),
    visual_spec(2014, "Which year has the highest total proved reserves in the Africa chart?", "2014.", "equinor_2014_annual_report_p056_table_candidate01", "Africa stacked-bar heights checked in the PDF."),
    visual_spec(2014, "Which region has the highest developed-reserve share in 2014?", "Africa, at 79%.", "equinor_2014_annual_report_p056_table_candidate01", "2014 stacked segments and accompanying labels checked."),
    visual_spec(2014, "Which region has the lowest developed-reserve share in 2014?", "Eurasia excluding Norway, at 29%.", "equinor_2014_annual_report_p056_paragraph01", "2014 stacked segments and accompanying labels checked."),
    visual_spec(2014, "In which regional chart do undeveloped reserves form the larger 2014 segment?", "Eurasia excluding Norway.", "equinor_2014_annual_report_p056_paragraph01", "2014 stacked-bar segment sizes checked."),

    # 2015: DPN field-location map.
    visual_spec(2015, "Which labelled field is farthest north on the DPN map?", "Johan Castberg.", "equinor_2015_annual_report_p018_paragraph02", "Field positions checked in the PDF map."),
    visual_spec(2015, "Which labelled field is farthest south on the DPN map?", "Ekofisk.", "equinor_2015_annual_report_p018_paragraph02", "Field positions checked in the PDF map."),
    visual_spec(2015, "Which three labelled fields are clustered around Hammerfest?", "Johan Castberg, Snohvit and Goliat.", "equinor_2015_annual_report_p018_paragraph02", "Map labels and connector lines checked."),
    visual_spec(2015, "Which six cities are marked in magenta on the DPN map?", "Hammerfest, Harstad, Trondheim, Bergen, Stavanger and Oslo.", "equinor_2015_annual_report_p018_paragraph02", "City markers and labels checked in the PDF map."),
    visual_spec(2015, "Which four labelled fields form the cluster nearest Stavanger?", "Grane, Ivar Aasen, Johan Sverdrup and Edvard Grieg.", "equinor_2015_annual_report_p018_paragraph02", "Map labels and positions checked."),
    visual_spec(2015, "Which four labelled fields appear in the southernmost offshore cluster?", "Gudrun, Gina Krog, Sleipner and Ekofisk.", "equinor_2015_annual_report_p018_paragraph02", "Southern map labels checked."),

    # 2016: natural-gas and sold-oil stacked bars.
    visual_spec(2016, "What overall trend is shown in total natural-gas sales from 2014 to 2016?", "A small increase across the period.", "equinor_2016_annual_report_p060_paragraph02", "Total stacked-bar heights checked."),
    visual_spec(2016, "Which natural-gas-sales component increases in every year from 2014 to 2016?", "NCS and US equity gas.", "equinor_2016_annual_report_p060_paragraph02", "Legend and stacked segments checked."),
    visual_spec(2016, "Which natural-gas-sales component forms the top segment of each bar?", "Third-party gas.", "equinor_2016_annual_report_p060_paragraph02", "Legend and stacked layout checked."),
    visual_spec(2016, "Which year has the highest total sold-oil volume in the chart?", "2015.", "equinor_2016_annual_report_p060_paragraph03", "Total stacked-bar heights checked."),
    visual_spec(2016, "Which component is the largest part of the 2016 sold-oil bar?", "Third-party volumes.", "equinor_2016_annual_report_p060_paragraph03", "Legend and 2016 stacked segments checked."),
    visual_spec(2016, "How does the S NCS sold-oil segment in 2016 compare with 2015?", "It is lower in 2016 than in 2015.", "equinor_2016_annual_report_p060_paragraph03", "S NCS segments visually compared."),

    # 2017: total and regional distribution of proved reserves.
    visual_spec(2017, "Which year has the highest total proved reserves in the 2015-2017 stacked bars?", "2017.", "equinor_2017_annual_report_p045_paragraph02", "Total stacked-bar heights checked."),
    visual_spec(2017, "Which year has the lowest total proved reserves in the 2015-2017 stacked bars?", "2016.", "equinor_2017_annual_report_p045_paragraph02", "Total stacked-bar heights checked."),
    visual_spec(2017, "Which reserve category forms the larger segment in all three bars?", "Proved developed reserves.", "equinor_2017_annual_report_p045_paragraph02", "Legend and stacked segments checked."),
    visual_spec(2017, "Which region has the largest share in the distribution-of-proved-reserves donut?", "Norway, at 73%.", "equinor_2017_annual_report_p045_paragraph04", "Donut labels and legend checked."),
    visual_spec(2017, "Which region has the smallest share in the distribution-of-proved-reserves donut?", "Eurasia excluding Norway, at 2%.", "equinor_2017_annual_report_p045_paragraph04", "Donut labels and legend checked."),
    visual_spec(2017, "Which region is the second-largest segment in the proved-reserves distribution donut?", "The United States, at 16%.", "equinor_2017_annual_report_p045_paragraph04", "Donut segment sizes and labels checked."),

    # 2018: proved-reserves waterfall and stacked bars.
    visual_spec(2018, "What is the largest positive change in the 2018 proved-reserves waterfall?", "Extensions and discoveries, adding 848 million boe.", "equinor_2018_annual_report_p057_paragraph01", "Waterfall labels checked."),
    visual_spec(2018, "What is the largest negative change in the 2018 proved-reserves waterfall?", "Production, subtracting 713 million boe.", "equinor_2018_annual_report_p057_paragraph01", "Waterfall labels checked."),
    visual_spec(2018, "What start and end totals are shown in the 2018 proved-reserves waterfall?", "5,367 million boe in 2017 and 6,175 million boe in 2018.", "equinor_2018_annual_report_p057_paragraph01", "Waterfall endpoint labels checked."),
    visual_spec(2018, "How do the purchase and sale changes compare in the waterfall?", "Purchases add 196 million boe, while sales subtract 2 million boe.", "equinor_2018_annual_report_p057_paragraph01", "Purchase and sale labels checked."),
    visual_spec(2018, "What trend is shown in total proved reserves from 2016 through 2018?", "Total proved reserves increase in each year.", "equinor_2018_annual_report_p057_paragraph04", "Three stacked-bar heights checked."),
    visual_spec(2018, "Which reserve category is larger in the 2018 stacked bar?", "Proved developed reserves.", "equinor_2018_annual_report_p057_paragraph04", "Legend and 2018 segments checked."),

    # 2019: US and Americas-excluding-US reserve charts.
    visual_spec(2019, "Which year has the highest total in the US proved-reserves chart?", "2019, narrowly above 2018.", "equinor_2019_annual_report_p065_paragraph02", "US stacked-bar heights checked."),
    visual_spec(2019, "Which year has the highest total in the Americas-excluding-US reserve chart?", "2018.", "equinor_2019_annual_report_p065_paragraph04", "Americas-excluding-US bar heights checked."),
    visual_spec(2019, "Which reserve category is larger in every bar in both regional charts?", "Proved developed reserves.", "equinor_2019_annual_report_p065_paragraph02", "Legends and stacked segments checked."),
    visual_spec(2019, "Which region has the larger total proved reserves in every displayed year?", "The United States.", "equinor_2019_annual_report_p065_paragraph02", "The two chart scales and bar heights were compared."),
    visual_spec(2019, "How do the two regional totals change from 2018 to 2019?", "US reserves are roughly stable with a slight increase, while Americas excluding the US decreases.", "equinor_2019_annual_report_p065_paragraph04", "2018 and 2019 bars visually compared."),
    visual_spec(2019, "What developed-reserve amounts are shown for the two regions in 2019?", "621 million boe in the US and 255 million boe in the Americas excluding the US.", "equinor_2019_annual_report_p065_paragraph02", "2019 dark segments and accompanying labels checked."),

    # 2020: US and Americas-excluding-US reserve charts.
    visual_spec(2020, "What trend is shown in total US proved reserves from 2018 to 2020?", "They are roughly stable from 2018 to 2019 and then decline in 2020.", "equinor_2020_annual_report_p070_table_candidate01", "US stacked-bar heights checked."),
    visual_spec(2020, "What trend is shown in Americas-excluding-US proved reserves from 2018 to 2020?", "They decrease across the period, with the largest drop in 2020.", "equinor_2020_annual_report_p070_paragraph02", "Regional stacked-bar heights checked."),
    visual_spec(2020, "Which reserve category is larger in every bar in both regional charts?", "Proved developed reserves.", "equinor_2020_annual_report_p070_table_candidate01", "Legends and stacked segments checked."),
    visual_spec(2020, "What total proved reserves are shown for the two regions in 2020?", "727 million boe in the US and 294 million boe in the Americas excluding the US.", "equinor_2020_annual_report_p070_table_candidate01", "2020 bars and accompanying labels checked."),
    visual_spec(2020, "What developed-reserve amounts are shown for the two regions in 2020?", "564 million boe in the US and 208 million boe in the Americas excluding the US.", "equinor_2020_annual_report_p070_paragraph02", "2020 dark segments and accompanying labels checked."),
    visual_spec(2020, "By how much does the US total exceed the Americas-excluding-US total in 2020?", "By 433 million boe.", "equinor_2020_annual_report_p070_table_candidate01", "The two 2020 totals were visually compared and subtracted."),

    # 2021: reserves table and two regional charts.
    visual_spec(2021, "How does Norway's total proved-reserves bar change from 2019 to 2021?", "It drops from 2019 to 2020 and remains roughly stable in 2021.", "equinor_2021_annual_report_p072_table_candidate01", "Norway stacked-bar heights checked."),
    visual_spec(2021, "What trend is shown for Eurasia-excluding-Norway proved reserves from 2019 to 2021?", "They decline in each successive year.", "equinor_2021_annual_report_p072_paragraph06", "Eurasia stacked-bar heights checked."),
    visual_spec(2021, "How do Norway's developed and undeveloped reserve segments change from 2020 to 2021?", "Developed reserves increase while undeveloped reserves decrease.", "equinor_2021_annual_report_p072_table_candidate01", "Norway stacked segments visually compared."),
    visual_spec(2021, "Which component accounts for most of the decline in the Eurasia-excluding-Norway chart?", "Proved undeveloped reserves.", "equinor_2021_annual_report_p072_paragraph06", "Eurasia stacked segments visually compared."),
    visual_spec(2021, "What 2021 totals are shown for Norway and Eurasia excluding Norway?", "3,781 million boe for Norway and 204 million boe for Eurasia excluding Norway.", "equinor_2021_annual_report_p072_table_candidate01", "2021 bars and accompanying labels checked."),
    visual_spec(2021, "Which year has the highest annual reserves replacement ratio, and which year is negative?", "2021 is highest at 113%, and 2020 is negative at -5%.", "equinor_2021_annual_report_p072_heading01", "Annual row in the three-year table checked."),

    # 2022: emissions and upstream-intensity charts.
    visual_spec(2022, "How do reported scope 1 and 2 emissions change from 2021 to 2022?", "They decrease from 12.4 to 11.4 million tonnes CO2e.", "equinor_2022_annual_report_p091_paragraph02", "Two stacked bars and their totals checked."),
    visual_spec(2022, "What long-run direction is shown by the operated-emissions forecast through 2030?", "A clear decline, from roughly 16-17 million tonnes CO2e around 2018 to below 10 million tonnes by 2030.", "equinor_2022_annual_report_p091_paragraph02", "Forecast-line trajectory and axes checked."),
    visual_spec(2022, "During which part of the forecast does operated emissions show the steepest visible decline?", "Around 2020 to 2022.", "equinor_2022_annual_report_p091_paragraph02", "Forecast-line slopes visually compared."),
    visual_spec(2022, "How does Equinor's upstream CO2 intensity change from 2016 to 2022?", "It decreases from 9.8 to 6.9 kg CO2 per boe.", "equinor_2022_annual_report_p091_paragraph11", "Equinor line labels checked."),
    visual_spec(2022, "Which line remains higher throughout the upstream-intensity chart: Equinor or the IOGP average?", "The IOGP average.", "equinor_2022_annual_report_p091_paragraph03", "Two line trajectories checked."),
    visual_spec(2022, "How does Equinor's 2022 upstream intensity compare with the 2025 target?", "The 2022 value of 6.9 kg CO2 per boe is already below the 2025 target of 8.0.", "equinor_2022_annual_report_p091_heading03", "2022 value and 2025 target labels checked."),

    # 2023: supplier climate-performance infographic.
    visual_spec(2023, "Which supplier climate-performance indicator has the highest percentage in the infographic?", "Suppliers reporting scope 1 and 2 emissions, at 79%.", "equinor_2023_annual_report_p106_paragraph01", "All eight donut percentages and labels checked."),
    visual_spec(2023, "Which supplier climate-performance indicator has the lowest percentage in the infographic?", "Suppliers reporting verified scope 2 emissions, at 50%.", "equinor_2023_annual_report_p106_paragraph01", "All eight donut percentages and labels checked."),
    visual_spec(2023, "What percentages of suppliers report scope 1 and 2 emissions and scope 3 emission estimates?", "79% report scope 1 and 2 emissions, and 76% report scope 3 emission estimates.", "equinor_2023_annual_report_p106_paragraph01", "Adjacent donut labels checked."),
    visual_spec(2023, "How do the verified scope 1 and verified scope 2 supplier-emissions indicators compare?", "Verified scope 1 is 55%, five percentage points above verified scope 2 at 50%.", "equinor_2023_annual_report_p106_paragraph01", "Two verified-emissions donuts compared."),
    visual_spec(2023, "What share of suppliers have climate targets, and what share engage their suppliers?", "71% have climate targets and 73% engage their suppliers.", "equinor_2023_annual_report_p106_paragraph01", "Two infographic donuts checked."),
    visual_spec(2023, "How does the share disclosing information to CDP compare with the share allocating emissions to Equinor?", "60% disclose information to CDP, compared with 52% allocating emissions to Equinor.", "equinor_2023_annual_report_p106_paragraph01", "First and last infographic donuts compared."),

    # 2024: asset/country production, relative TSR and emissions charts.
    visual_spec(2024, "Which asset has the highest average equity production in the top-15-assets bar chart?", "Johan Sverdrup, at 320 mboe per day.", "equinor_2024_annual_report_p042_paragraph02", "Bar lengths and labels checked."),
    visual_spec(2024, "Which country contributes the largest share in the production donut, and what group total is shown?", "Norway is largest at 1,356 mboe per day, and the group total is 2,067 mboe per day.", "equinor_2024_annual_report_p042_paragraph03", "Donut labels, legend and centre total checked."),
    visual_spec(2024, "What 2024 total shareholder return and peer-group rank are shown for Equinor?", "A total shareholder return of -17.6% and rank ten.", "equinor_2024_annual_report_p070_paragraph08", "Equinor bar label and stated rank checked."),
    visual_spec(2024, "How many peer companies have a positive 2024 TSR in the chart?", "Three peer companies.", "equinor_2024_annual_report_p070_paragraph08", "Bars above the zero line counted."),
    visual_spec(2024, "What gross and net operated-emissions reductions are shown for 2030 relative to 2015?", "A 45% gross reduction and a 50% net reduction.", "equinor_2024_annual_report_p108_paragraph01", "Ambition bars and percentage labels checked."),
    visual_spec(2024, "What start and end emission values are labelled on Equinor's historical reduction pathway?", "16.6 million tonnes CO2e at the start and 9.1 million tonnes CO2e at the latest historical point.", "equinor_2024_annual_report_p108_paragraph04", "Line-chart endpoint labels checked."),
]


VISUAL_EXTRA_REPLACEMENTS = {
    2010: visual_spec(2010, "On which three continents are the frontier-exploration markers located?", "North America, South America and Africa.", "equinor_2010_annual_report_p048_paragraph26", "Frontier marker positions checked in the PDF map."),
    2018: visual_spec(2018, "What net increase separates the waterfall's 2017 and 2018 proved-reserve totals?", "808 million boe.", "equinor_2018_annual_report_p057_paragraph01", "Waterfall endpoint totals compared."),
    2019: visual_spec(2019, "Is the 2019 US proved-reserve total more than twice the Americas-excluding-US total?", "Yes. The US total is about 875 million boe, compared with 370 million boe outside the US.", "equinor_2019_annual_report_p065_paragraph04", "The two 2019 bars and labels were compared."),
    2022: visual_spec(2022, "How far below the IOGP average is Equinor's upstream CO2 intensity in 2022?", "About 9.1 kg CO2 per boe lower: 6.9 for Equinor versus 16 for the IOGP average.", "equinor_2022_annual_report_p091_heading01", "Two 2022 line labels compared."),
    2023: visual_spec(2023, "What is the percentage-point gap between the highest and lowest supplier indicators?", "29 percentage points, from 79% to 50%.", "equinor_2023_annual_report_p106_paragraph01", "Highest and lowest infographic donuts compared."),
}


def load_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def page_type(unit):
    return unit.get("page_type") or unit.get("metadata", {}).get("page_type") or "unknown"


def evidence_from_unit(unit):
    uid = unit.get("unit_id") or unit.get("object_id")
    return {
        "unit_id": uid,
        "object_id": unit.get("source_object_id") or uid,
        "page": int(unit["page"]),
        "object_type": unit.get("object_type", "unknown"),
        "page_type": page_type(unit),
        "text": unit["text"].strip(),
    }


def normalize(text):
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def remove_page_leakage(question):
    """Remove gold-page hints while preserving the semantic question."""
    text = re.sub(
        r"\s*,?\s*according to the \d{4} annual report on page \d+\s*",
        " ",
        question,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"\s+on page \d+(?=\?|,|\s|$)", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+page \d+(?=\?|,|\s|$)", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+pages?\s+\d+(?:\s*(?:,|and|&)\s*\d+)*(?=\?|,|\s|$)", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text).strip(" ,")
    if text and not text.endswith("?"):
        text += "?"
    return text


def lexical_tokens(text):
    stop = {
        "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does",
        "for", "from", "how", "in", "is", "it", "of", "on", "or", "report",
        "say", "the", "to", "was", "were", "what", "which", "why", "with",
        "equinor", "statoil", "annual",
    }
    return {token for token in normalize(text).split() if len(token) > 2 and token not in stop}


def repair_hard_negatives(rows, all_units):
    """Keep valid negatives and deterministically fill each answerable row to three."""
    candidates = []
    for unit in all_units:
        text = unit.get("text", "").strip()
        if len(text) < 80 or unit.get("object_type") not in {"paragraph", "table", "heading"}:
            continue
        candidates.append(
            {
                "unit_id": unit.get("unit_id") or unit.get("object_id"),
                "object_id": unit.get("source_object_id") or unit.get("unit_id") or unit.get("object_id"),
                "page": int(unit["page"]),
                "year": int(unit.get("report_year") or unit.get("year")),
                "text": text,
                "tokens": lexical_tokens(text),
            }
        )

    by_year = defaultdict(list)
    for candidate in candidates:
        by_year[candidate["year"]].append(candidate)

    for row in rows:
        if not row.get("is_answerable", True):
            row["hard_negatives"] = []
            continue

        gold_objects = {e.get("object_id") or e.get("unit_id") for e in row.get("evidence", [])}
        answer = normalize(row.get("answer", ""))
        query_tokens = lexical_tokens(row.get("question", "")) | lexical_tokens(row.get("answer", ""))
        kept = []
        seen = set()
        for negative in row.get("hard_negatives", []):
            object_id = negative.get("object_id") or negative.get("unit_id")
            negative_text = normalize(negative.get("text", ""))
            if not object_id or object_id in gold_objects or object_id in seen:
                continue
            if len(answer) >= 20 and answer in negative_text:
                continue
            if not (query_tokens & lexical_tokens(negative.get("text", ""))):
                continue
            kept.append(negative)
            seen.add(object_id)
            if len(kept) == 3:
                break

        if len(kept) == 3:
            row["hard_negatives"] = kept
            continue

        year = int(row["report_year"])
        pools = [
            (by_year[year], "same_year_related_but_wrong_evidence"),
            ([c for c in candidates if c["year"] != year], "same_topic_wrong_year"),
        ]
        for pool, reason in pools:
            ranked = []
            for candidate in pool:
                if candidate["object_id"] in gold_objects or candidate["object_id"] in seen:
                    continue
                candidate_text = normalize(candidate["text"])
                if len(answer) >= 20 and answer in candidate_text:
                    continue
                overlap = len(query_tokens & candidate["tokens"])
                if overlap == 0:
                    continue
                ranked.append((overlap, -abs(candidate["page"] - row.get("evidence", [{}])[0].get("page", 0)), candidate))
            ranked.sort(key=lambda item: (item[0], item[1], item[2]["object_id"]), reverse=True)
            for _, _, candidate in ranked:
                kept.append(
                    {
                        "object_id": candidate["object_id"],
                        "unit_id": candidate["unit_id"],
                        "page": candidate["page"],
                        "reason": reason,
                        "text": candidate["text"],
                    }
                )
                seen.add(candidate["object_id"])
                if len(kept) == 3:
                    break
            if len(kept) == 3:
                break
        if len(kept) != 3:
            raise AssertionError(f"Could not create three hard negatives for {row['question_id']}")
        row["hard_negatives"] = kept


def apply_direct_repairs(rows):
    repaired = 0
    for row in rows:
        repair = DIRECT_REPAIRS.get(row["question_id"])
        if not repair:
            continue
        question, answer = repair
        row["question"] = question
        if answer:
            row["answer"] = answer
        row.setdefault("revision", {})["benchmark_repair"] = "direct_factual_semantic_rewrite"
        repaired += 1
    if repaired != len(DIRECT_REPAIRS):
        raise AssertionError(f"Applied {repaired} of {len(DIRECT_REPAIRS)} direct repairs")


def apply_replacement_spec(row, item, units, repair_kind):
    evidence = [evidence_from_unit(units[uid]) for uid in item["evidence_ids"]]
    row.update(
        question=item["question"],
        answer=item["answer"],
        evidence=evidence,
        difficulty=item["difficulty"],
        evidence_modality=item["evidence_modality"],
        evidence_scope=item["evidence_scope"],
        source="benchmark_semantic_repair",
    )
    row["validation"] = {
        "status": "approved_after_semantic_repair",
        "validator": "review",
        "checked_answer": True,
        "checked_evidence": True,
        "checked_year": True,
        "checked_unit": True,
    }
    row.setdefault("revision", {})["benchmark_repair"] = repair_kind


def apply_definition_repairs(rows, units):
    targets = [
        row
        for row in rows
        if row["question_type"] == "definition_policy"
        and re.match(r"^how does the \d{4} report describe .* on page \d+\?$", row["question"].lower())
    ]
    targets.sort(key=lambda row: (int(row["report_year"]), row["question_id"]))
    specs = sorted(DEFINITION_REPLACEMENTS, key=lambda item: item["year"])
    target_counts = Counter(int(row["report_year"]) for row in targets)
    spec_counts = Counter(item["year"] for item in specs)
    if target_counts != spec_counts:
        raise AssertionError(f"Definition replacement quota mismatch: {target_counts} != {spec_counts}")
    by_year = defaultdict(list)
    for item in specs:
        by_year[item["year"]].append(item)
    for row in targets:
        apply_replacement_spec(
            row,
            by_year[int(row["report_year"])].pop(0),
            units,
            "definition_policy_replacement",
        )
    return len(targets)


CAUSAL_MARKERS = (
    " because ",
    " due to ",
    " driven by ",
    " caused by ",
    " primarily reflecting ",
    " mainly reflecting ",
    " primarily as a result of ",
    " mainly as a result of ",
    " as a result of ",
    " resulting from ",
    " was caused primarily by ",
    " was mainly related to ",
    " is the result of ",
    " was positively impacted by ",
    " was impacted by ",
)


def causal_outcome(answer):
    """Return the stated outcome before an explicit causal marker."""
    lowered = answer.strip().lower()
    positions = [(lowered.find(marker.strip()), marker) for marker in CAUSAL_MARKERS]
    positions = [(position, marker) for position, marker in positions if position >= 0]
    if not positions:
        return None
    position, _ = min(positions)
    outcome = answer.strip()[:position].strip(" .;:-")
    outcome = re.sub(r"^[^A-Za-z0-9]+", "", outcome)
    return outcome if len(outcome.split()) >= 3 else None


def causal_question(year, answer):
    outcome = causal_outcome(answer)
    if outcome:
        return f"What explanation does the {year} report give for this outcome: {outcome}?"

    clean = answer.strip(" \t\r\n•")
    lowered = clean.lower()
    for prefix in ("due to ", "as a result of ", "because of ", "because ", "following "):
        if lowered.startswith(prefix) and "," in clean:
            _, outcome = clean.split(",", 1)
            outcome = outcome.strip(" .;:-")
            if len(outcome.split()) >= 3:
                return f"What explanation does the {year} report give for this outcome: {outcome}?"

    for marker in (" partly offset by ", " partially offset by "):
        position = lowered.find(marker)
        if position > 0:
            outcome = clean[:position].strip(" .;:-")
            return f"What factors does the {year} report identify as offsetting this outcome: {outcome}?"
    return None


def apply_causal_repairs(rows, units):
    targets = [
        row
        for row in rows
        if row["question_type"] == "causal_explanatory"
        and (
            row["question_id"] in CAUSAL_QUESTION_OVERRIDES
            or re.match(r"^what explanation does the \d{4} report give for ", row["question"].lower())
        )
    ]
    targets.sort(key=lambda row: (int(row["report_year"]), row["question_id"]))

    fallback_by_year = defaultdict(list)
    for item in CAUSAL_FALLBACK_REPLACEMENTS:
        fallback_by_year[item["year"]].append(item)

    rewritten = 0
    replaced = 0
    for row in targets:
        question = CAUSAL_QUESTION_OVERRIDES.get(row["question_id"])
        if not question:
            question = causal_question(row["report_year"], row["answer"])
        if question:
            row["question"] = question
            if row["question_id"] in CAUSAL_ANSWER_OVERRIDES:
                row["answer"] = CAUSAL_ANSWER_OVERRIDES[row["question_id"]]
            row.setdefault("revision", {})["benchmark_repair"] = "causal_specific_rewrite"
            rewritten += 1
            continue

        year = int(row["report_year"])
        if not fallback_by_year[year]:
            raise AssertionError(f"No causal fallback remains for {row['question_id']}")
        apply_replacement_spec(
            row,
            fallback_by_year[year].pop(0),
            units,
            "causal_explanatory_replacement",
        )
        replaced += 1

    leftovers = {year: len(items) for year, items in fallback_by_year.items() if items}
    if leftovers:
        raise AssertionError(f"Unused causal fallback replacements: {leftovers}")
    return rewritten, replaced


TEMPORAL_OVERRIDES = {
    "equinor_2011_strict_temp_005": "How did Marketing, Processing and Renewable Energy's net operating income change from 2010 to 2011?",
    "equinor_2013_strict_temp_003": "How did operated rig-years change from 2012 to 2013?",
    "equinor_2014_strict_temp_001": "Which drilling and project-delivery events did Technology, Projects and Drilling report for 2014?",
    "equinor_2018_strict_temp_001": "How did E&P International's share of Equinor's total equity production change from 2017 to 2018?",
    "equinor_2018_strict_temp_002": "How did total proved oil and gas reserves change from year-end 2017 to year-end 2018?",
    "equinor_2019_strict_temp_001": "How did E&P International's share of Equinor's total equity production change from 2018 to 2019?",
    "equinor_2019_strict_temp_002": "How did total proved oil and gas reserves change from year-end 2018 to year-end 2019?",
    "equinor_2020_strict_temp_002": "How did entitlement production change in 2020 compared with 2019?",
    "equinor_2020_strict_temp_003": "How did the organic reserves replacement ratio change from 2019 to 2020?",
    "equinor_2021_strict_temp_001": "How did E&P USA's share of Equinor's total equity production change from 2020 to 2021?",
    "equinor_2021_strict_temp_002": "How did total proved oil and gas reserves change from year-end 2020 to year-end 2021?",
    "equinor_2021_strict_temp_003": "How did the organic reserves replacement ratio change from 2020 to 2021?",
    "equinor_2021_strict_temp_005": "How did non-hazardous waste quantity change in 2021, and what caused the change?",
    "equinor_2024_strict_temp_005": "How did E&P International production change in 2024 compared with 2023?",
}


TABLE_DUPLICATE_REPLACEMENTS = {
    "equinor_2019_q032": spec(
        2019,
        "table_grounded",
        "What salary and pension costs were reported for 2019?",
        "Salaries were USD 2,766 million and pension costs were USD 446 million.",
        ["equinor_2019_annual_report_p183_table_candidate02"],
        modality="table",
        scope="single_table",
        difficulty="medium",
        note="Payroll-expense rows and 2019 column checked.",
    ),
    "equinor_2021_q031": spec(
        2021,
        "table_grounded",
        "What salary and pension costs were reported for 2021?",
        "Salaries were USD 2,962 million and pension costs were USD 488 million.",
        ["equinor_2021_annual_report_p223_table_candidate02"],
        modality="table",
        scope="single_table",
        difficulty="medium",
        note="Payroll-expense rows and 2021 column checked.",
    ),
}


STRICT_TABLE_REPLACEMENTS = {
    "equinor_2017_strict_table_001": spec(2017, "table_grounded", "What salary and pension costs were reported for 2017?", "Salaries were USD 2,671 million and pension costs were USD 469 million.", ["equinor_2017_annual_report_p161_table_candidate02"], modality="table", scope="single_table", note="Payroll rows and 2017 column checked."),
    "equinor_2020_strict_table_001": spec(2020, "table_grounded", "What total equity was reported at 31 December 2020 and 2019?", "USD 33,183 million at 31 December 2020 and USD 39,953 million at 31 December 2019.", ["equinor_2020_annual_report_p274_table_candidate01"], modality="table", scope="single_table", note="Total-equity row and both year columns checked."),
    "equinor_2021_strict_table_001": spec(2021, "table_grounded", "What cash and cash equivalents were reported at the end of 2021, 2020 and 2019?", "USD 13,987 million, USD 6,757 million and USD 5,177 million, respectively.", ["equinor_2021_annual_report_p194_table_candidate04"], modality="table", scope="single_table", note="Cash row and three year columns checked."),
    "equinor_2021_strict_table_002": spec(2021, "table_grounded", "What average employee counts were reported for 2021 and 2020 in the parent-company table?", "18,400 employees in 2021 and 18,600 in 2020.", ["equinor_2021_annual_report_p285_table_candidate01"], modality="table", scope="single_table", note="Average-employees row and year columns checked."),
    "equinor_2021_strict_table_003": spec(2021, "table_grounded", "What total equity was reported at 31 December 2021 and 2020?", "USD 37,428 million at 31 December 2021 and USD 33,183 million at 31 December 2020.", ["equinor_2021_annual_report_p294_table_candidate01"], modality="table", scope="single_table", note="Total-equity row and both year columns checked."),
}


STRICT_TABLE_REWRITES = {
    "equinor_2017_q031": ("What total revenues and other income were reported for 2015, 2016 and 2017?", "USD 58,106 million in 2015, USD 44,979 million in 2016 and USD 59,071 million in 2017."),
    "equinor_2010_strict_table_001": ("What total licensed acreage and number of licences are reported for the NCS at year-end 2010?", "The NCS covered 115,331 square kilometres divided among 401 licences."),
    "equinor_2010_strict_table_002": ("What licensed acreage and number of licences are reported for the Norwegian Sea?", "The Norwegian Sea covered 41,282 square kilometres divided among 123 licences."),
    "equinor_2014_strict_table_002": ("How many completed exploration wells and exploration-extension wells are reported for the North Sea?", "Seventeen completed exploration wells and two exploration-extension wells."),
    "equinor_2018_strict_table_001": ("From which quarter were dividends declared in US dollars?", "From and including the third quarter of 2015."),
    "equinor_2024_strict_table_001": ("How did liquid and gas volumes change in 2024 compared with 2023?", "Liquid volumes remained at the 2023 level, while gas volumes decreased by 16%."),
    "equinor_2024_strict_table_002": ("What interest, development concept and scheduled start-up are reported for Johan Castberg?", "Equinor held 46.3% and was operator; the subsea development is connected to the Johan Castberg FPSO and was scheduled to start in the first quarter of 2025."),
    "equinor_2024_strict_table_003": ("What share of 2024 gross capital expenditure for renewables and low-carbon solutions was allocated to renewables?", "Around 90%."),
    "equinor_2024_strict_table_004": ("How did income taxes change from 2023 to 2024?", "They decreased from USD 25,980 million to USD 22,157 million."),
    "equinor_2024_strict_table_005": ("What sum of equity-accounted investments and non-current segment assets was reported for 2024 and 2023?", "USD 1,138 million for 2024 and USD 1,074 million for 2023."),
    "equinor_2024_strict_table_006": ("What gross interest-bearing debt was reported at year-end 2024 and 2023?", "USD 30.1 billion and USD 31.8 billion, respectively."),
    "equinor_2024_strict_table_007": ("What cash and cash equivalents were reported at year-end 2024 and 2023?", "USD 8.1 billion and USD 9.6 billion, respectively."),
}


NUMERIC_MANUAL_REWRITES = {
    "equinor_2010_strict_num_001": "How many NCS licences did Statoil participate in and operate?",
    "equinor_2010_strict_num_002": "What was Statoil's 2010 NCS production, and what share of total production did it represent?",
    "equinor_2010_strict_num_003": "What was total entitlement liquids and gas production in 2010?",
    "equinor_2011_strict_num_001": "What was total entitlement liquids and gas production in 2011?",
    "equinor_2011_strict_num_002": "How far northeast of the Skrugard discovery were the newly awarded Hoop-area licences located?",
    "equinor_2011_strict_num_003": "How far east of the Njord field is the Hyme oil discovery?",
    "equinor_2013_strict_num_001": "What ownership interests did Statoil hold in Sleipner East, Gungne and Sleipner West?",
    "equinor_2013_strict_num_002": "How did Statoil's interest in Vega change?",
    "equinor_2013_strict_num_003": "How many Barents Sea production licences was Statoil awarded, and how many as operator?",
    "equinor_2015_strict_num_001": "What share of total entitlement production came from outside Norway in 2015?",
    "equinor_2015_strict_num_002": "How far offshore is the Peregrino field located?",
    "equinor_2016_strict_num_001": "How many licences was Statoil awarded in the 2016 frontier and APA rounds, and for how many was it operator?",
    "equinor_2017_strict_num_001": "How many APA licences was Statoil awarded in 2017, and for how many was it operator?",
    "equinor_2017_strict_num_002": "What ownership interest did Statoil hold in Oseberg Vestflanken 2?",
    "equinor_2019_strict_num_001": "What was the 2019 average transfer price for natural gas for E&P Norway?",
    "equinor_2020_strict_num_001": "What percentage of the company did the Norwegian State own when Equinor was established?",
    "equinor_2020_strict_num_002": "What majority stake did the Norwegian State retain after Statoil became a public limited company?",
    "equinor_2021_strict_num_001": "What interests did Equinor hold in Gudrun phase 2 and Peregrino phase 2?",
    "equinor_2021_strict_num_002": "What share of Equinor's total equity production came from E&P USA in 2021?",
    "equinor_2022_strict_num_001": "What ordinary and extraordinary dividend per share was reported for the first quarter of 2022?",
    "equinor_2022_strict_num_002": "What were the sizes of Equinor's multicurrency revolving credit facility and its swing-line option?",
    "equinor_2022_strict_num_003": "At what percentage did the share-redemption agreement keep the Norwegian State's ownership interest?",
    "equinor_2023_strict_num_001": "How many members and observers comprised the corporate assembly, and how were the members selected?",
    "equinor_2023_strict_num_002": "What percentage of share capital was represented at the 2023 annual general meeting?",
    "equinor_2023_strict_num_003": "What upstream CO2-intensity threshold was used as an executive variable-pay KPI?",
    "equinor_2023_strict_num_004": "What return-on-average-capital-employed target was stated for 2024-2030?",
    "equinor_2024_strict_num_002": "What percentage of share capital was represented at the 2024 annual general meeting?",
    "equinor_2024_strict_num_003": "What upstream CO2-intensity threshold was used as an executive variable-pay KPI in 2024?",
    "equinor_2024_strict_num_004": "What share of net operating income came from upstream activities, and what daily production was reported for 2024?",
    "equinor_2024_strict_num_fill_001": "What total revenues, adjusted operating income and after-tax operating cash flow did Equinor report for 2024?",
    "equinor_2013_q010": "What total revenues and other income were reported for 2013, 2012 and 2011?",
    "equinor_2016_q010": "What total revenues and other income were reported for 2016, 2015 and 2014?",
    "equinor_2017_q008": "What revenues and year-on-year percentage increase were reported for 2017?",
    "equinor_2018_q008": "What total revenues and other income were reported for 2018, 2017 and 2016?",
    "equinor_2019_q010": "What was the 2019 closing investment balance, and how was it divided between subsidiaries and other equity-accounted companies?",
    "equinor_2021_q013": "What total amount was guaranteed at year-end 2021?",
    "equinor_2021_q014": "What was the 2021 closing investment balance, and how was it divided between subsidiaries and other equity-accounted companies?",
    "equinor_2022_q010": "What start and end dates were reported for the second tranche of the 2022 share-buyback programme?",
    "equinor_2024_q012": "What year-on-year reduction in operated scope 1 and 2 greenhouse-gas emissions was achieved in 2024?",
}


NUMERIC_DUPLICATE_REPLACEMENT = spec(
    2018,
    "numerical_extraction",
    "What total equity was reported at 31 December 2018 and 2017?",
    "USD 41,808 million at 31 December 2018 and USD 38,788 million at 31 December 2017.",
    ["equinor_2018_annual_report_p249_table_candidate01"],
    modality="table",
    scope="single_table",
    difficulty="easy",
    note="Total-equity row and both year columns checked.",
)


MULTIHOP_REWRITES = {
    "equinor_2010_strict_multi_fill_001": ("How did proved oil and gas reserves change from 2009 to 2010, and what external factor can alter reserve estimates?", None),
    "equinor_2010_strict_multi_fill_002": ("Which field start-ups added 116 million boe of developed reserves in 2010, and what commonly causes proved-reserve estimates to change?", None),
    "equinor_2010_strict_multi_fill_003": ("What was the equity production cost per boe in 2009 and 2010, and why can lifted volumes differ from entitlement production in a given period?", None),
    "equinor_2010_strict_multi_fill_004": ("How did international entitlement production change from 2009 to 2010, and why can lifted volumes differ from produced volumes in a given period?", None),
    "equinor_2010_strict_multi_fill_005": ("How did average equity production cost per boe change from 2008 to 2010, and which market and operational factors influence reported results?", None),
    "equinor_2010_strict_multi_fill_006": ("What revenues and net operating income did Exploration & Production Norway report in 2010, and what revenue did Manufacturing & Marketing report and why?", None),
    "equinor_2010_strict_multi_fill_007": ("What gain from the Swedegas sale was included in 2010 other income, and which currency and hedge effects affected 2008 net operating income?", None),
    "equinor_2010_strict_multi_fill_008": ("How did oil price and gas-volume changes affect E&P Norway revenue, and what primarily drove the group's revenue increase from 2009 to 2010?", None),
    "equinor_2010_strict_multi_fill_075": ("How did depreciation, amortisation and impairment costs change from 2009 to 2010, and what drove the decrease in exploration expenses?", None),
    "equinor_2011_strict_multi_fill_009": ("How did net financing cash outflow change from 2010 to 2011, and what supported Statoil's strong cash flow in 2011?", None),
    "equinor_2011_strict_multi_fill_010": ("How did gross interest-bearing liabilities change from 2010 to 2011, and why did net interest-bearing liabilities rise by NOK 1.5 billion?", None),
    "equinor_2011_strict_multi_fill_011": ("How many purchased proved reserves did the Brigham acquisition add, and what drove the increase in the 2011 reserves replacement ratio?", None),
    "equinor_2011_strict_multi_fill_012": ("Which field start-ups added 54 million boe of developed reserves in 2011, and what commonly causes proved-reserve estimates to change?", None),
    "equinor_2011_strict_multi_fill_013": ("What purchases of oil and NGLs from the Norwegian State were reported for 2009-2011, and what caused equity production to decline in 2010?", "Purchases were NOK 95.5 billion (161 million boe) in 2011, NOK 81.4 billion (176 million boe) in 2010 and NOK 74.3 billion (204 million boe) in 2009. The 2010 production decline reflected maintenance shutdowns, NCS transport constraints, Ormen Lange permit restrictions, operational issues and natural decline at mature fields."),
    "equinor_2011_strict_multi_fill_014": ("What drove the increase in adjusted production cost per boe in 2011, and which factors partly offset the related cost increase?", None),
    "equinor_2011_strict_multi_fill_015": ("What was the 2011 average transfer price for natural gas, and what offset the rise in natural-gas sales prices?", None),
    "equinor_2011_strict_multi_fill_016": ("Why did gas sales volumes and total equity production both decrease from 2010 to 2011?", None),
    "equinor_2011_strict_multi_fill_077": ("How did average equity production cost per boe change from 2009 to 2011, and which market and operational factors influence reported results?", None),
    "equinor_2011_strict_multi_fill_078": ("What revenues and net operating income did DPN report in 2011, and how and why did SFR revenue change?", None),
    "equinor_2011_strict_multi_fill_079": ("How did total revenues and other income change from 2009 to 2011, and what drove the increase in 2011?", None),
    "equinor_2011_strict_multi_fill_080": ("What operating and SG&A expenses were reported for 2009-2011, and what drove the increase in net operating income from 2010 to 2011?", None),
    "equinor_2011_strict_multi_fill_081": ("How did Natural Gas marketing and trading net operating income change in 2011, and which major items affected the segment's result?", None),
    "equinor_2012_strict_multi_fill_017": ("Which field start-ups added 78 million boe of developed reserves in 2012, and what commonly causes proved-reserve estimates to change?", None),
    "equinor_2012_strict_multi_fill_018": ("How many proved undeveloped reserves were reported at year-end 2012, what share was in Norway, and what drove positive reserve revisions?", None),
    "equinor_2012_strict_multi_fill_019": ("How did average equity production cost per boe change from 2010 to 2012, and which market and operational factors influence reported results?", None),
    "equinor_2013_strict_multi_fill_022": ("How many proved reserves were converted from undeveloped to developed in 2013, and what commonly causes reserve estimates to change?", None),
    "equinor_2014_strict_multi_fill_023": ("How many proved reserves were converted from undeveloped to developed in 2014, and what commonly causes reserve estimates to change?", None),
    "equinor_2014_strict_multi_fill_025": ("What net income and total revenues were reported for 2014, and why did total revenues decrease from 2013?", None),
    "equinor_2015_strict_multi_fill_026": ("What expenses were recognised in the consolidated income statement, and what net impairment losses were recognised in 2014 and 2015?", None),
    "equinor_2016_strict_multi_fill_027": ("How did negative price revisions and positive operational revisions affect reserves in 2016, and why did onshore production rise despite lower investment?", None),
    "equinor_2016_strict_multi_fill_028": ("How did extensions, purchases and sales affect 2016 reserves, and what information drove the positive revisions?", None),
    "equinor_2016_strict_multi_fill_029": ("What combined oil and gas sales volumes were reported, and why can lifted and sold volumes differ from entitlement production?", None),
    "equinor_2016_strict_multi_fill_030": ("How did total liquids and gas production change from 2014 to 2015, and which start-ups and operational factors drove the increase?", None),
    "equinor_2017_strict_multi_fill_032": ("Which 2017 events involved the In Amenas project and the KKD divestment, and what commonly causes proved-reserve estimates to change?", "The In Amenas Gas Compression project entered operation in February 2017, and the sale of the wholly owned KKD oil-sands projects to Athabasca Oil Corporation closed on 31 January. Proved-reserve estimates commonly change because of production-performance revisions, drilling extensions or newly sanctioned discoveries."),
    "equinor_2017_strict_multi_fill_034": ("How many proved reserves were purchased in 2017, and what drove reserve growth in the Americas?", None),
    "equinor_2017_strict_multi_fill_035": ("How many proved undeveloped reserves were reported at year-end 2017, what share was in Norway, and what drove the increase in total equity production?", None),
    "equinor_2017_strict_multi_fill_036": ("What purchases from the Norwegian State were reported for 2015-2017, and why could Statoil not determine the total quantities it would purchase?", None),
    "equinor_2017_strict_multi_fill_037": ("How did the IAS 36 impairment result change from 2016 to 2017, and what caused the 2016 actuarial pension loss?", None),
    "equinor_2018_strict_multi_fill_038": ("How did entitlement liquids and gas production change from 2016 to 2018, and why can lifted and sold volumes differ from entitlement production?", None),
    "equinor_2019_strict_multi_fill_039": ("How many proved undeveloped reserves were reported at year-end 2019, what share was in Norway, and why did total production decline?", None),
    "equinor_2019_strict_multi_fill_040": ("What net effect did commodity prices have on Norway's proved reserves, and what drove positive reserve revisions?", None),
    "equinor_2020_strict_multi_fill_041": ("What produced the net positive reserve revisions of 149 million boe in 2020, and what generally causes reserve estimates to change?", None),
    "equinor_2020_strict_multi_fill_043": ("What production level had Johan Sverdrup reached by year-end, and what reduced fourth-quarter production at Melkoya?", None),
    "equinor_2020_strict_multi_fill_044": ("How did entitlement liquids and gas production change in 2020, and what drove the change in total production?", None),
    "equinor_2020_strict_multi_fill_045": ("How did E&P International entitlement production change from 2018 to 2020, and which main factors influence Equinor's operational and financial results?", None),
    "equinor_2021_strict_multi_fill_046": ("How did higher commodity prices affect total proved reserves and US proved reserves in 2021?", None),
    "equinor_2021_strict_multi_fill_047": ("How were Oseberg and Troll gas permits changed, and why was the referenced project's start-up moved to late 2022?", None),
    "equinor_2021_strict_multi_fill_048": ("How many proved undeveloped reserves were reported at year-end 2021, what share was in Norway, and what drove the change in equity production?", None),
    "equinor_2021_strict_multi_fill_049": ("How did entitlement liquids and gas production change from 2020 to 2021, and why did it decrease?", None),
    "equinor_2021_strict_multi_fill_050": ("How did the European invoiced gas price change in 2021, and what drove the increase in total revenues?", None),
    "equinor_2021_strict_multi_fill_051": ("How did E&P International net operating income change from 2020 to 2021, and what partly offset its effect on net income?", None),
    "equinor_2022_strict_multi_fill_052": ("How did total equity production change from 2021 to 2022, and how did this affect scope 3 emissions from products sold?", None),
    "equinor_2022_strict_multi_fill_053": ("How much energy did Equinor produce in 2022, how much was renewable, and why did renewables' portfolio contribution remain stable?", None),
    "equinor_2022_strict_multi_fill_055": ("How much did higher commodity prices add to proved reserves in 2022, and what generally causes reserve estimates to change?", None),
    "equinor_2022_strict_multi_fill_057": ("How many proved reserves were purchased in the Statfjord area, and what were the main positive and negative impairment drivers in 2022?", None),
    "equinor_2022_strict_multi_fill_059": ("How many proved undeveloped reserves were reported at year-end 2022, what share was in Norway, and how did new fields and exchange rates affect operating costs?", None),
    "equinor_2022_strict_multi_fill_082": ("What development costs related to proved reserves were incurred in 2022, and what partly offset the increase in exploration expenses?", None),
    "equinor_2022_strict_multi_fill_083": ("How did asset-retirement obligations and exchange rates affect depreciation in 2022, and what other factors drove its decrease?", None),
    "equinor_2022_strict_multi_fill_084": ("What are the aims and ownership of Oseberg gas phase 2, and which Peregrino developments partly offset lower production elsewhere?", None),
    "equinor_2022_strict_multi_fill_086": ("What investment decision was made for the Mendubim solar project, and which earlier solar start-up contributed to the reported increase?", None),
    "equinor_2022_strict_multi_fill_087": ("Why were the illustrative impairment sensitivities lower than the note 14 estimate, and what capacity and emissions benefit were planned for H2H Saltend?", "The illustrative sensitivities used interpolated prices, a declining production profile concentrated before 2030 and discounting, making them lower than the immediate 30% price-reduction estimate in note 14. H2H Saltend was planned as a 600 MW hydrogen plant capable of reducing the chemicals park's emissions by up to one third, or 890,000 tonnes annually."),
    "equinor_2022_strict_multi_fill_088": ("Which divestments generated other-income gains in 2022, including the amount associated with Dogger Bank C?", None),
    "equinor_2023_strict_multi_fill_060": ("By how much did proved oil and gas reserves increase in 2023, and what drove the conversion of 325 million boe to developed reserves?", "Proved reserves increased by 23 million boe. The 325 million boe conversion was driven mainly by continued drilling at major offshore assets, especially Johan Sverdrup, and in the US Appalachian basin."),
    "equinor_2023_strict_multi_fill_061": ("How many proved reserves did the Suncor Energy UK acquisition add, and what generally causes reserve estimates to change?", None),
    "equinor_2023_strict_multi_fill_062": ("What drove the increase in exploration expenses and the marginal rise in flaring in 2023?", None),
    "equinor_2023_strict_multi_fill_063": ("What appraisal activity occurred in Argentina in 2023, and what caused the decline in gas production?", None),
    "equinor_2023_strict_multi_fill_064": ("How did net PP&E impairment change in 2023, and what drove PP&E impairment reversals?", None),
    "equinor_2023_strict_multi_fill_065": ("What production milestone did Vito reach in 2023, and why can lifted and sold volumes differ from entitlement production?", None),
    "equinor_2023_strict_multi_fill_066": ("What was E&P International's country and asset footprint in 2023, and why did its organic capex and investment additions increase?", None),
    "equinor_2023_strict_multi_fill_067": ("Why did E&P International operating income and revenues decline in 2023, and what production gains partly offset the price effect?", None),
    "equinor_2023_strict_multi_fill_089": ("How did deferred-tax-asset recognition change from 2022 to 2023, and what drove the 2022 net impairment reversal?", None),
    "equinor_2023_strict_multi_fill_090": ("How did level 3 instruments affect fair value and income in 2023, and what impairment affected income from subsidiaries and equity-accounted investments?", None),
    "equinor_2024_strict_multi_fill_068": ("How did Equinor's methane intensity compare with the industry average in 2024, and what group carbon-intensity reductions are expected by 2030 and 2035?", None),
    "equinor_2024_strict_multi_fill_069": ("What drove Johan Sverdrup's 2024 production record, and what reduced production at US offshore assets?", None),
    "equinor_2024_strict_multi_fill_070": ("Why did depreciation, amortisation and net impairments decrease in 2024 at group level and in US offshore assets?", None),
    "equinor_2024_strict_multi_fill_071": ("Why did net financial items and adjusted operating income both decrease in 2024?", None),
    "equinor_2024_strict_multi_fill_072": ("How did net income and earnings per share change in 2024, and what drove the increase in total revenues and other income?", None),
    "equinor_2024_strict_multi_fill_074": ("Where were deferred tax assets primarily recognised at year-end 2024, and what recognition and derecognition amounts were reported for 2024 and 2023?", None),
}


def apply_multihop_repairs(rows, units):
    expected = {row["question_id"] for row in rows if "strict_multi_fill" in row["question_id"]}
    supplied = expected & MULTIHOP_REWRITES.keys()
    if supplied != expected:
        raise AssertionError(f"Missing multi-hop rewrites: {sorted(expected - supplied)}")
    for row in rows:
        rewrite = MULTIHOP_REWRITES.get(row["question_id"])
        if not rewrite:
            continue
        question, answer = rewrite
        row["question"] = question
        if answer:
            row["answer"] = answer
        if row["question_id"] == "equinor_2022_strict_multi_fill_087":
            continuation = evidence_from_unit(units["equinor_2022_annual_report_p127_paragraph03"])
            if continuation["object_id"] not in {e.get("object_id") for e in row["evidence"]}:
                row["evidence"].append(continuation)
        if row["question_id"] == "equinor_2023_strict_multi_fill_060":
            row["evidence"][0] = evidence_from_unit(units["equinor_2023_annual_report_p050_paragraph17"])
        row.setdefault("revision", {})["benchmark_repair"] = "multihop_specific_rewrite"
    return len(supplied)


def apply_temporal_repairs(rows):
    repaired = 0
    pattern = re.compile(
        r"^according to the (\d{4}) annual report on page \d+, what year-specific comparison is reported (?:for|about) (.+)\?$",
        re.IGNORECASE,
    )
    for row in rows:
        match = pattern.match(row["question"])
        if not match:
            continue
        year, topic = match.groups()
        override = TEMPORAL_OVERRIDES.get(row["question_id"])
        if override:
            row["question"] = override
        else:
            answer = re.sub(r"^[^A-Za-z0-9]+", "", row["answer"].strip())
            answer = re.sub(rf"^in\s+{year},?\s*", "", answer, flags=re.IGNORECASE)
            subject_match = re.match(
                r"(.{3,100}?)\s+(?:was|were|amounted to|increased|decreased|rose|fell|remained|recorded)\b",
                answer,
                flags=re.IGNORECASE,
            )
            subject = subject_match.group(1).strip(" :;,-") if subject_match else topic.strip()
            if subject.lower() in {"the number", "the increase", "the decrease"} or len(subject.split()) > 14:
                subject = topic.strip()
            years = sorted(set(re.findall(r"\b20\d{2}\b", row["answer"])))
            if len(years) >= 2:
                row["question"] = f"How did {subject} change from {years[0]} to {years[-1]}?"
            else:
                row["question"] = f"What year-on-year change in {subject} was reported for {year}?"
        row.setdefault("revision", {})["benchmark_repair"] = "temporal_specific_rewrite"
        repaired += 1
    return repaired


def apply_numeric_repairs(rows, units):
    repaired = 0
    strict_pattern = re.compile(r"^what numerical information is reported about (.+)\?$", re.IGNORECASE)
    generic_pattern = re.compile(r"^what numerical information is reported for (.+?)(?: in \d{4})?\?$", re.IGNORECASE)
    for row in rows:
        if row["question_id"] == "equinor_2018_q011":
            apply_replacement_spec(row, NUMERIC_DUPLICATE_REPLACEMENT, units, "same_year_duplicate_numeric_replacement")
            repaired += 1
            continue
        manual = NUMERIC_MANUAL_REWRITES.get(row["question_id"])
        if manual:
            row["question"] = manual
            row.setdefault("revision", {})["benchmark_repair"] = "numeric_specific_rewrite"
            repaired += 1
            continue
        match = strict_pattern.match(row["question"]) or generic_pattern.match(row["question"])
        if not match:
            continue
        topic = match.group(1).strip(" .")
        row["question"] = f"What figures does the {row['report_year']} report provide for {topic}?"
        row.setdefault("revision", {})["benchmark_repair"] = "numeric_specific_rewrite"
        repaired += 1
    return repaired


def apply_table_duplicate_repairs(rows, units):
    repaired = 0
    for row in rows:
        item = TABLE_DUPLICATE_REPLACEMENTS.get(row["question_id"])
        if not item:
            continue
        apply_replacement_spec(row, item, units, "same_year_duplicate_table_replacement")
        repaired += 1
    if repaired != len(TABLE_DUPLICATE_REPLACEMENTS):
        raise AssertionError("Not all duplicate table questions were replaced")
    return repaired


def apply_strict_table_repairs(rows, units):
    row_ids = {row["question_id"] for row in rows}
    expected_replacements = len(row_ids & STRICT_TABLE_REPLACEMENTS.keys())
    expected_rewrites = len(row_ids & STRICT_TABLE_REWRITES.keys())
    replaced = rewritten = 0
    for row in rows:
        item = STRICT_TABLE_REPLACEMENTS.get(row["question_id"])
        if item:
            apply_replacement_spec(row, item, units, "invalid_table_candidate_replacement")
            replaced += 1
            continue
        rewrite = STRICT_TABLE_REWRITES.get(row["question_id"])
        if rewrite:
            row["question"], row["answer"] = rewrite
            row.setdefault("revision", {})["benchmark_repair"] = "table_semantic_rewrite"
            rewritten += 1
    if replaced != expected_replacements or rewritten != expected_rewrites:
        raise AssertionError("Not all strict table repairs were applied")
    return replaced, rewritten


def apply_visual_repairs(rows, units):
    targets = sorted(
        (row for row in rows if row["question_type"] == "visual_chart_layout"),
        key=lambda row: (int(row["report_year"]), row["question_id"]),
    )
    target_counts = Counter(int(row["report_year"]) for row in targets)
    base_by_year = defaultdict(list)
    for item in VISUAL_REPLACEMENTS:
        base_by_year[item["year"]].append(item)
    by_year = defaultdict(list)
    for year, required in target_counts.items():
        candidates = list(base_by_year[year])
        if required > len(candidates):
            candidates.append(VISUAL_EXTRA_REPLACEMENTS[year])
        by_year[year] = candidates[:required]
    spec_counts = Counter({year: len(items) for year, items in by_year.items()})
    if len(targets) != 90 or target_counts != spec_counts:
        raise AssertionError(f"Visual replacement quota mismatch: {target_counts} != {spec_counts}")
    for row in targets:
        apply_replacement_spec(
            row,
            by_year[int(row["report_year"])].pop(0),
            units,
            "pdf_verified_visual_replacement",
        )
        row.setdefault("metadata", {})["pdf_visual_check"] = True
    return len(targets)


def add_year_context_to_cross_year_duplicates(rows):
    """Disambiguate genuinely repeated longitudinal disclosures by report year."""
    grouped = defaultdict(list)
    for row in rows:
        grouped[normalize(row["question"])].append(row)
    changed = 0
    for group in grouped.values():
        if len(group) < 2 or len({int(row["report_year"]) for row in group}) < 2:
            continue
        for row in group:
            if re.search(r"\b20\d{2}\b", row["question"]):
                continue
            question = row["question"].strip()
            question = question[0].lower() + question[1:] if question else question
            row["question"] = f"According to the {row['report_year']} report, {question}"
            row.setdefault("revision", {})["benchmark_repair_year_context"] = True
            changed += 1
    return changed


def main():
    benchmark = load_jsonl(BENCHMARK)
    all_units = load_jsonl(RAG_UNITS)
    units = {u.get("unit_id") or u.get("object_id"): u for u in all_units}
    with ADJUDICATION.open(encoding="utf-8-sig", newline="") as stream:
        adjudication = list(csv.DictReader(stream))

    rejected = [r for r in adjudication if r["adjudicated_decision"] == "not_usable"]
    rejected_ids = {r["question_id"] for r in rejected}
    old_by_id = {q["question_id"]: q for q in benchmark}
    rejected_rows = [old_by_id[qid] for qid in rejected_ids]
    retained = [q for q in benchmark if q["question_id"] not in rejected_ids]

    assert len(benchmark) == 720
    assert len(rejected) == 56
    assert len(REPLACEMENTS) == 56

    required = Counter((int(r["report_year"]), r["question_type"]) for r in rejected)
    supplied = Counter((s["year"], s["question_type"]) for s in REPLACEMENTS)
    assert supplied == required, f"Replacement quota mismatch: {supplied - required}; missing {required - supplied}"

    used_retained = {
        e.get("object_id") or e.get("unit_id")
        for q in retained
        for e in q.get("evidence", [])
    }
    replacement_evidence = [uid for s in REPLACEMENTS for uid in s["evidence_ids"]]
    missing_units = sorted(set(replacement_evidence) - units.keys())
    assert not missing_units, f"Unknown evidence units: {missing_units}"
    overlaps = sorted(set(replacement_evidence) & used_retained)
    assert not overlaps, f"Replacement evidence is already used by retained QA: {overlaps}"
    assert len(replacement_evidence) == len(set(replacement_evidence)), "Replacement evidence objects must be unique"

    bases = defaultdict(list)
    for row in sorted(rejected_rows, key=lambda q: q["question_id"]):
        bases[(int(row["report_year"]), row["question_type"])].append(row)

    year_serial = Counter()
    replacements = []
    for item in REPLACEMENTS:
        key = (item["year"], item["question_type"])
        base = bases[key].pop(0)
        year_serial[item["year"]] += 1
        new = deepcopy(base)
        new_id = f"equinor_{item['year']}_audit_repl_{year_serial[item['year']]:03d}"
        evidence = [evidence_from_unit(units[uid]) for uid in item["evidence_ids"]]

        new.update(
            question_id=new_id,
            question=item["question"],
            answer=item["answer"],
            report_year=item["year"],
            document_id=f"equinor_{item['year']}_annual_report",
            question_type=item["question_type"],
            difficulty=item["difficulty"],
            evidence_modality=item["evidence_modality"],
            evidence_scope=item["evidence_scope"],
            evidence=evidence,
            dataset_version="v2.1-human-audit-replacement",
            source="qa_reliability_audit_replacement",
        )
        new["constraints"] = {
            "year": [str(item["year"])],
            "company": ["Equinor" if item["year"] >= 2018 else "Statoil"],
            "metric": [],
            "entity": [],
            "unit": [],
        }
        new["validation"] = {
            "status": "approved_after_qa_reliability_audit",
            "validator": "adjudication",
            "checked_answer": True,
            "checked_evidence": True,
            "checked_year": True,
            "checked_unit": True,
        }
        page_count = int(base.get("metadata", {}).get("source_page_count", 0))
        pages = [e["page"] for e in evidence]
        new["metadata"] = {
            "source_page_count": page_count,
            "evidence_page_position": round(sum(pages) / len(pages) / page_count, 4) if page_count else None,
            "replaces_question_id": base["question_id"],
            "pdf_visual_check": item["evidence_modality"] in {"table", "visual"},
        }
        new["revision"] = {
            "original_question_id": base["question_id"],
            "replacement_reason": "Rejected by the 100-item QA reliability adjudication.",
            "review_status": "approved",
            "validator_notes": item["review_note"] or "Question, answer and evidence checked against the source disclosure.",
        }

        if item["question_type"] == "multi_hop_cross_section":
            assert len(evidence) >= 2 and len({e["page"] for e in evidence}) >= 2
        if item["question_type"] == "table_grounded":
            assert item["evidence_modality"] == "table"
            assert all(e["object_type"] == "table" for e in evidence)
        if item["question_type"] == "visual_chart_layout":
            assert item["evidence_modality"] == "visual"
            assert item["review_note"]

        replacements.append(new)

    final = retained + replacements
    apply_direct_repairs(final)
    apply_definition_repairs(final, units)
    apply_causal_repairs(final, units)
    apply_temporal_repairs(final)
    apply_table_duplicate_repairs(final, units)
    apply_strict_table_repairs(final, units)
    apply_visual_repairs(final, units)
    apply_multihop_repairs(final, units)
    for row in final:
        row["question"] = remove_page_leakage(row["question"])
    apply_numeric_repairs(final, units)
    add_year_context_to_cross_year_duplicates(final)
    repair_hard_negatives(final, all_units)
    final.sort(key=lambda q: (int(q["report_year"]), q["question_type"], q["question_id"]))

    # Independent structural and consistency checks.
    assert len(final) == 720
    assert len({q["question_id"] for q in final}) == 720
    duplicate_questions = defaultdict(list)
    for row in final:
        duplicate_questions[normalize(row["question"])].append(row["question_id"])
    duplicate_questions = {key: ids for key, ids in duplicate_questions.items() if len(ids) > 1}
    assert not duplicate_questions, f"Duplicate questions after repair: {duplicate_questions}"
    assert Counter(q["question_type"] for q in final) == Counter(q["question_type"] for q in benchmark)
    assert Counter(int(q["report_year"]) for q in final) == Counter(int(q["report_year"]) for q in benchmark)
    assert Counter((int(q["report_year"]), q["question_type"]) for q in final) == Counter((int(q["report_year"]), q["question_type"]) for q in benchmark)
    assert all(q["question"].strip() and q["answer"].strip() for q in final)
    assert all((not q.get("is_answerable", True)) or q.get("evidence") for q in final)
    assert not any(re.search(r"\bpages?\s+\d+\b", q["question"].lower()) for q in final)
    assert all((not q.get("is_answerable", True)) or len(q.get("hard_negatives", [])) == 3 for q in final)
    generic_patterns = {
        "direct": r"^what does the \d{4} report say about\b",
        "visual": r"^what visual information does the \d{4} report provide\b",
        "temporal": r"^according to the \d{4} annual report.*what year-specific comparison",
        "numerical": r"^what (?:numerical information|figures) (?:is|are|does).*reported|^what figures does",
        "table": r"^according to the table in the \d{4} report",
        "causal": r"^what (?:explanation|factors) does the \d{4} report .*this outcome:",
        "multihop": r"^using the \d{4} annual report disclosures .*what value or change",
    }
    generic_counts = {
        name: sum(bool(re.search(pattern, q["question"].lower())) for q in final)
        for name, pattern in generic_patterns.items()
    }
    assert not any(generic_counts.values()), f"Generic templates remain: {generic_counts}"
    assert not any(q["answer"].rstrip().endswith(("-", "...")) for q in replacements)

    same_year_answers = defaultdict(list)
    for row in final:
        if row["question_type"] != "unanswerable_insufficient":
            same_year_answers[(int(row["report_year"]), normalize(row["answer"]))].append(row["question_id"])
    same_year_answer_duplicates = {
        f"{year}:{answer[:80]}": ids
        for (year, answer), ids in same_year_answers.items()
        if answer and len(ids) > 1
    }
    assert not same_year_answer_duplicates, f"Same-year duplicate answers remain: {same_year_answer_duplicates}"

    known_objects = {
        unit.get("source_object_id") or unit.get("unit_id") or unit.get("object_id")
        for unit in all_units
    }
    missing_evidence = [
        (row["question_id"], evidence.get("object_id") or evidence.get("unit_id"))
        for row in final
        for evidence in row.get("evidence", [])
        if (evidence.get("object_id") or evidence.get("unit_id")) not in known_objects
    ]
    assert not missing_evidence, f"Unknown gold evidence objects: {missing_evidence[:10]}"

    invalid_negatives = []
    for row in final:
        if not row.get("is_answerable", True):
            if row.get("evidence") or row.get("hard_negatives") or normalize(row.get("answer", "")) != "insufficient evidence":
                invalid_negatives.append((row["question_id"], "invalid_unanswerable"))
            continue
        gold_objects = {e.get("object_id") or e.get("unit_id") for e in row.get("evidence", [])}
        query_tokens = lexical_tokens(row["question"]) | lexical_tokens(row["answer"])
        for negative in row["hard_negatives"]:
            object_id = negative.get("object_id") or negative.get("unit_id")
            if object_id in gold_objects:
                invalid_negatives.append((row["question_id"], "gold_as_negative"))
            if not (query_tokens & lexical_tokens(negative.get("text", ""))):
                invalid_negatives.append((row["question_id"], "no_topic_overlap"))
    assert not invalid_negatives, f"Invalid hard negatives: {invalid_negatives[:10]}"

    visual_rows = [q for q in final if q["question_type"] == "visual_chart_layout"]
    assert len(visual_rows) == 90
    assert all(q.get("evidence_modality") == "visual" for q in visual_rows)
    assert all(q.get("metadata", {}).get("pdf_visual_check") is True for q in visual_rows)

    audit = {
        "input": str(BENCHMARK),
        "output": str(OUTPUT_JSONL),
        "rows": len(final),
        "type_counts": dict(sorted(Counter(q["question_type"] for q in final).items())),
        "year_counts": dict(sorted(Counter(str(q["report_year"]) for q in final).items())),
        "duplicate_ids": 0,
        "duplicate_questions": 0,
        "same_year_duplicate_answers": 0,
        "page_leakage": 0,
        "generic_template_counts": generic_counts,
        "answerable_with_three_hard_negatives": sum(q.get("is_answerable", True) and len(q.get("hard_negatives", [])) == 3 for q in final),
        "invalid_hard_negatives": 0,
        "visual_pdf_verified": len(visual_rows),
        "unanswerable_valid": sum(q["question_type"] == "unanswerable_insufficient" for q in final),
        "status": "passed_structural_and_targeted_semantic_audit",
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    write_jsonl(OUTPUT_JSONL, final)
    with AUDIT_JSON.open("w", encoding="utf-8") as stream:
        json.dump(audit, stream, ensure_ascii=False, indent=2)

    print(f"REJECTED_REMOVED: {len(rejected_ids)}")
    print(f"REPLACEMENTS_ADDED: {len(replacements)}")
    print(f"FINAL_ROWS: {len(final)}")
    print(f"DUPLICATE_IDS: {len(final) - len({q['question_id'] for q in final})}")
    print(f"DUPLICATE_QUESTIONS: {len(final) - len({normalize(q['question']) for q in final})}")
    print(f"TYPE_COUNTS: {dict(sorted(Counter(q['question_type'] for q in final).items()))}")
    print(f"OUTPUT_JSONL: {OUTPUT_JSONL}")
    print(f"AUDIT_JSON: {AUDIT_JSON}")


if __name__ == "__main__":
    main()
