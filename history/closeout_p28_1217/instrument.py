import ast
def instrument(raw):
    # Time the existing methods without replacing their tensor operations.
    tree=ast.parse(raw)
    cls=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=='Qwen4ExpPLEDiskOffloadEmbedding')
    def decorate(fn,label):
        fn.decorator_list.append(ast.parse('timed28('+repr(label)+')',mode='eval').body)
    def scope(node,label):
        return ast.With(items=[ast.withitem(context_expr=ast.parse('span28('+repr(label)+')',mode='eval').body)],body=[node])
    def scopes(block):
        for i,x in enumerate(block):
            if isinstance(x,(ast.For,ast.If)):
                scopes(x.body);scopes(x.orelse)
            if not isinstance(x,(ast.Assign,ast.Expr)):continue
            line=ast.unparse(x)
            for start,label in [('packed[name] = torch.index_select','prepack'),('pos = torch.searchsorted','search'),('miss = (~hit).nonzero','miss_index'),('rows[hit] =','merge_hit'),('rows[miss] =','merge_miss'),('torch.index_select(rows','scatter'),('target.copy_','direct_copy'),('expected = self._next_ids','id_snapshot')]:
                if line.startswith(start):
                    block[i]=scope(x,label)
                    break
    for fn in cls.body:
        if not isinstance(fn,ast.FunctionDef):continue
        if fn.name in ['_distinct_ids','_gather_host_rows','_copy_predicted_rows','_take_next_read','start_next_read','_read_rows']:
            decorate(fn,fn.name)
            scopes(fn.body)
            for child in fn.body:
                if isinstance(child,ast.FunctionDef) and child.name=='read':
                    decorate(child,'reader_job')
                    scopes(child.body)
    text=ast.unparse(ast.fix_missing_locations(cls))
    assert 'span28(\'scatter\')' in text
    if 'class _PrefetchedRows' in raw:assert "span28('prepack')" in text
    lines=raw.splitlines(True)
    src=''.join(lines[:cls.lineno-1])+'from meter import timed28,span28\n'+text+'\n'+''.join(lines[cls.end_lineno:])
    compile(src,'instrumented.py','exec')
    return src
