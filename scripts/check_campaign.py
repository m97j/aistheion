import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from aistheion.campaign import assess_campaign
from aistheion.engine import write_json


def main():
    parser=argparse.ArgumentParser(description="Assess measured campaign; never submits jobs or spends money")
    parser.add_argument("campaign",type=Path)
    parser.add_argument("--profiles",type=Path,required=True,help="JSON profile_id -> profile JSON filename")
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    campaign=json.loads(args.campaign.read_text(encoding="utf-8"))
    paths=json.loads(args.profiles.read_text(encoding="utf-8"))
    profiles={k:json.loads((args.profiles.parent/v).read_text(encoding="utf-8")) for k,v in paths.items()}
    result=assess_campaign(campaign,profiles)
    write_json(args.output,result)
    print(json.dumps(result,indent=2))
    return 0 if result["status"]=="ready-for-review" else 2


if __name__=="__main__":
    raise SystemExit(main())
