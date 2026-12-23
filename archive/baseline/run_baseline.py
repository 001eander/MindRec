"""One-command training, analysis, prediction reload verification and handoff."""
from train import parser,run
from verify_and_finalize import verify_and_finalize

if __name__=='__main__':
    args=parser().parse_args()
    run(args)
    verify_and_finalize(args.out,args.train,args.aux)
