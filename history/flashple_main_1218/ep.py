import conf,sys,runpy
old=conf.tree
base=conf.config
conf.tree=lambda k:conf.D/'port' if k=='E' else old(k)
conf.config=lambda kind,k:base(kind,'B' if k=='E' else k)
runpy.run_path('audit4.py',run_name='__main__')
