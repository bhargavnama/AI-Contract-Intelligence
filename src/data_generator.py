import os
import random
import pandas as pd

# Define clause categories
CATEGORIES = [
    "Termination",
    "Payment",
    "Confidentiality",
    "Liability",
    "Non-Compete",
    "General"
]

# Random lists for filling templates
COMPANIES = ["Acme Corp", "Beta Solutions", "Cyberdyne Systems", "Initech", "Hooli Corp", "Stark Industries", "Wayne Enterprises", "Umbrella Corp", "Globex Corporation", "Tyrell Corp"]
DATES = ["January 1, 2026", "June 30, 2026", "December 31, 2026", "immediately", "within thirty (30) days"]
DAYS = ["10", "14", "30", "60", "90", "180"]
CURRENCIES = ["USD", "EUR", "GBP"]
STATES = ["California", "New York", "Delaware", "Texas", "Illinois", "Washington", "Florida"]
AMOUNTS = ["1,000", "5,000", "10,000", "25,000", "50,000", "100,000"]
PERCENTAGES = ["5%", "10%", "15%", "1.5%", "2%"]

# Templates for each clause type
TEMPLATES = {
    "Termination": [
        "Either party may terminate this Agreement at any time, with or without cause, upon {days} days prior written notice to the other party.",
        "This Agreement shall terminate automatically and immediately upon the insolvency or bankruptcy of either party.",
        "Either party may terminate this Agreement immediately upon written notice if the other party breaches any material term and fails to cure such breach within {days} days.",
        "Upon termination of this Agreement, all licenses granted hereunder shall immediately cease, and the Service Provider shall return all client data.",
        "This Agreement will commence on the Effective Date and remain in effect for a period of one (1) year, unless terminated earlier in accordance with this Section.",
        "The Company reserves the right to terminate this agreement immediately and without notice if the Employee is convicted of any felony or commits act of gross negligence.",
        "Upon termination or expiration of this contract, the Client shall pay all outstanding fees accrued up to the date of termination within {days} days.",
        "If a party terminates this Agreement for convenience, the terminating party shall pay a cancellation fee of ${amount}.",
        "This contract may be terminated by mutual written agreement of both parties at any time.",
        "Following termination of this Agreement, the provisions of Sections regarding Confidentiality and Liability shall survive."
    ],
    "Payment": [
        "The Client shall pay the Contractor the sum of ${amount} {currency} per month for the services provided under this Agreement.",
        "All invoices submitted by the Vendor shall be paid by the Customer within {days} days of receipt of such invoice.",
        "Late payments shall accrue interest at a rate of {pct} per month, or the maximum rate permitted by law, whichever is lower.",
        "Payment for all deliverables shall be made via wire transfer to the bank account specified by the Service Provider.",
        "The fees specified in Exhibit A are exclusive of all taxes, which shall be the sole responsibility of the Client.",
        "The Contractor shall submit bi-weekly invoices detailing the hours worked and tasks completed during the period.",
        "A non-refundable deposit of ${amount} shall be paid by the Client upon execution of this Agreement.",
        "In the event of a billing dispute, the Client must notify the Provider within {days} days, but shall pay any undisputed portion on time.",
        "All payments under this Agreement shall be made in {currency} unless otherwise agreed in writing by the parties.",
        "The Consultant shall be reimbursed for all reasonable out-of-pocket travel and lodging expenses approved in advance."
    ],
    "Confidentiality": [
        "Each party agrees to hold all Confidential Information disclosed by the other party in strict confidence and use it only for the purposes of this Agreement.",
        "Confidential Information shall not include information that is already in the public domain or was independently developed without breach of this Agreement.",
        "The Receiving Party shall limit access to the Disclosing Party's Confidential Information to those employees who have a legitimate need to know.",
        "The obligations of confidentiality under this Agreement shall survive the termination or expiration of this Agreement for a period of {days} years.",
        "Proprietary materials, trade secrets, and customer lists of the Disclosing Party shall remain the exclusive property of the Disclosing Party.",
        "In the event of a breach of this Confidentiality section, the Disclosing Party shall be entitled to seek injunctive relief in addition to monetary damages.",
        "All written Confidential Information shall be returned to the Disclosing Party or destroyed within {days} days of written request.",
        "The parties agree that a breach of this Confidentiality Clause will cause irreparable harm for which monetary damages alone would be inadequate.",
        "This Agreement does not grant the Receiving Party any license or ownership rights in the Disclosing Party's Confidential Information.",
        "No party shall disclose the terms or existence of this Agreement to any third party without the prior written consent of the other party."
    ],
    "Liability": [
        "In no event shall either party be liable to the other for any indirect, incidental, special, punitive, or consequential damages, including loss of profits.",
        "The maximum aggregate liability of the Vendor under this Agreement shall not exceed the total fees paid by the Customer in the preceding twelve (12) months.",
        "The Client agrees to indemnify, defend, and hold harmless the Service Provider from any claims arising out of the Client's use of the deliverables.",
        "Nothing in this Agreement shall exclude or limit either party's liability for death, personal injury, fraud, or gross negligence.",
        "The limitations of liability set forth in this Section shall apply regardless of the form of action, whether in contract, tort, or otherwise.",
        "Neither party shall be liable for any failure or delay in performance due to circumstances beyond their reasonable control, including acts of God.",
        "The Customer assumes all responsibility and liability for decisions made based on the data provided by the software platform.",
        "Except as explicitly provided herein, all services and deliverables are provided on an 'as-is' and 'as-available' basis without warranties of any kind.",
        "The total liability of the Contractor for any single claim arising under this contract shall be capped at ${amount}.",
        "Any action arising out of or related to this Agreement must be brought within one (1) year after the cause of action accrues."
    ],
    "Non-Compete": [
        "During the term of this Agreement and for {days} months thereafter, the Consultant shall not engage in any business that directly competes with the Client.",
        "The Employee agrees not to solicit, recruit, or hire any employees or independent contractors of the Employer for a period of {days} months after termination.",
        "The restricted geographic territory for this non-compete obligation shall encompass the State of {state} and any area within {days} miles.",
        "The Contractor shall not perform similar services for any direct competitor of the Client during the active term of this contract.",
        "The Employee agrees not to solicit or attempt to divert any current customers or clients of the Company for competitive purposes.",
        "If any court of competent jurisdiction finds any provision of this Non-Compete Section to be overly broad, it shall be modified to the minimum extent necessary.",
        "The Consultant acknowledges that the restrictions in this Section are reasonable and necessary to protect the Client's legitimate business interests.",
        "A breach of the non-solicitation covenants shall entitle the Employer to recover damages and seek a restraining order.",
        "This non-compete covenant applies to the Consultant in their capacity as a shareholder, partner, director, officer, employee, or agent of any competitor.",
        "The Employee represents that their execution of this Agreement does not violate any prior non-compete or non-disclosure agreement."
    ],
    "General": [
        "This Agreement shall be governed by, and construed in accordance with, the laws of the State of {state}, without regard to conflict of law principles.",
        "This Agreement constitutes the entire agreement between the parties and supersedes all prior proposals, agreements, or understandings.",
        "No amendment, modification, or waiver of any provision of this Agreement shall be effective unless in writing and signed by both parties.",
        "If any provision of this Agreement is held to be invalid or unenforceable, the remaining provisions shall continue in full force and effect.",
        "All notices required under this Agreement shall be in writing and delivered by registered mail or recognized courier to the addresses listed herein.",
        "Neither party may assign or transfer this Agreement or any of its rights hereunder without the prior written consent of the other party.",
        "The headings in this Agreement are for convenience of reference only and shall not affect its interpretation or construction.",
        "The failure of either party to enforce any right or provision of this Agreement shall not constitute a waiver of such right or provision.",
        "This Agreement may be executed in counterparts, each of which shall be deemed an original, but all of which together shall constitute one instrument.",
        "The relationship of the parties is that of independent contractors, and nothing herein shall create a partnership, joint venture, or agency."
    ]
}

def generate_clause(category):
    template = random.choice(TEMPLATES[category])
    clause = template.format(
        days=random.choice(DAYS),
        amount=random.choice(AMOUNTS),
        currency=random.choice(CURRENCIES),
        pct=random.choice(PERCENTAGES),
        state=random.choice(STATES),
        company=random.choice(COMPANIES),
        date=random.choice(DATES)
    )
    return clause

def generate_dataset(num_contracts=50):
    records = []
    
    for contract_id in range(1, num_contracts + 1):
        contract_type = random.choice([
            "Service Agreement", "Non-Disclosure Agreement", "Employment Contract", 
            "Software License Agreement", "Vendor Contract", "Consulting Agreement"
        ])
        contract_name = f"{random.choice(COMPANIES)} - {contract_type} (v{random.randint(1, 4)})"
        
        # Generate a realistic contract containing clauses
        # Let's say each contract has 1 to 3 clauses of each type, randomized
        clauses_in_contract = []
        for cat in CATEGORIES:
            # General clauses are usually more frequent
            num_clauses = random.randint(1, 3) if cat == "General" else random.randint(1, 2)
            for _ in range(num_clauses):
                text = generate_clause(cat)
                clauses_in_contract.append((text, cat))
                
        # Shuffle clauses so the contract flow is slightly mixed but still somewhat structured
        random.shuffle(clauses_in_contract)
        
        # Save records
        for seq_idx, (text, cat) in enumerate(clauses_in_contract):
            records.append({
                "contract_id": contract_id,
                "contract_name": contract_name,
                "clause_index": seq_idx,
                "text": text,
                "clause_type": cat
            })
            
    df = pd.DataFrame(records)
    return df

if __name__ == "__main__":
    print("Generating synthetic contract clause dataset...")
    df = generate_dataset(num_contracts=50)
    
    # Create data directory if it doesn't exist
    os.makedirs("data", exist_ok=True)
    df.to_csv("data/contract_clauses.csv", index=False)
    
    print(f"Generated {len(df)} clauses across {df['contract_id'].nunique()} contracts.")
    print("Sample generated records:")
    print(df.head(5))
